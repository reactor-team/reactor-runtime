"""Serving the runtime — assembly, the run entry, and the command.

The one place the runtime's concrete shape is named: build the runner, hand it
to the HTTP server, supervise the two with a service. :func:`main` is the
command that boots a model from the ``reactor.yaml`` in the working directory —
it reads only the model reference and leaves the rest of the manifest to the
platform.

This is also the runtime's one configuration boundary: the manifest names the
model, and the surrounding deployment names everything else (bind address, the
ICE servers and port range, the congestion-control and per-sender bitrate
limits, the video codec preference order, the lifecycle timeouts) through
environment variables.
The transport and lifecycle config objects stay free of environment reads; the
small adapter here is the only place that translates the outside world into
them.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.metadata
import os

from reactor_runtime import log
from reactor_runtime.core import RuntimeConfig, RuntimeState, SessionState
from reactor_runtime.environment import (
    bool_env,
    duration_env,
    float_env,
    int_env,
    log_level_from_env,
)
from reactor_runtime.http import HttpServer
from reactor_runtime.manifest import load_workspace
from reactor_runtime.metrics import RuntimeMetrics
from reactor_runtime.runner import Runner
from reactor_runtime.secrets import export_secrets
from reactor_runtime.service import Service
from reactor_runtime.transport.livekit import LiveKitRouter, livekit_available
from reactor_runtime.transport.router import TransportRouter, Transports
from reactor_runtime.transport.webrtc.config import (
    CodecEntry,
    IceServer,
    IceTransportPolicy,
    WebRtcConfig,
)
from reactor_runtime.transport.webrtc.peer import _VIDEO_CODEC_BY_NAME, WebRtcPeerFactory
from reactor_runtime.transport.webrtc.router import WebRtcRouter

# Public STUN server used when no STUN/TURN is configured, so the SDP answer
# carries a server-reflexive candidate. A same-host client still connects on
# host candidates without it, but anything across a NAT needs one. An operator
# overrides it (or adds TURN) through STUN_SERVERS / TURN_SERVERS, or turns it
# off with STUN_SERVERS=none.
_DEFAULT_STUN_SERVER = "stun:stun.l.google.com:19302"

logger = log.get_logger(__name__)


def _version() -> str:
    """Return the installed runtime version, or ``"unknown"`` when running from source."""
    try:
        return importlib.metadata.version("reactor-runtime")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _csv(name: str) -> list[str]:
    """Return the comma-separated, whitespace-trimmed values of env var *name*."""
    return [item.strip() for item in os.getenv(name, "").split(",") if item.strip()]


def _ice_servers_from_env() -> tuple[IceServer, ...]:
    """Build the ICE servers offered for candidate gathering from the environment.

    Reads ``STUN_SERVERS`` (comma-separated ``stun:`` URLs) and ``TURN_SERVERS``
    (comma-separated ``username;credential;url`` entries). When neither is set,
    falls back to a single public STUN server so the runtime still gathers a
    server-reflexive candidate.

    ``STUN_SERVERS=none`` turns STUN off: the runtime gathers host candidates
    only (plus any ``TURN_SERVERS``), and answers as soon as they are gathered
    instead of waiting on a STUN server. Use it when the client runs on the
    same host or network as the runtime, where host candidates are enough.

    Every other ``STUN_SERVERS`` entry must start with ``stun:`` or ``stuns:``,
    in lower case: those are the only credential-less servers the media engine
    accepts, and any other entry would fail every connection, so the runtime
    refuses to start instead.

    Raises:
        SystemExit: If a ``TURN_SERVERS`` entry is not ``username;credential;url``,
            if ``STUN_SERVERS`` lists ``none`` beside a URL, or if a
            ``STUN_SERVERS`` entry does not start with ``stun:`` or ``stuns:``.
    """
    stun = _csv("STUN_SERVERS")
    stun_off = [url.lower() for url in stun] == ["none"]
    if not stun_off and any(url.lower() == "none" for url in stun):
        raise SystemExit("STUN_SERVERS must be either 'none' or a list of stun: URLs, not both")
    if stun_off:
        stun = []
    for url in stun:
        # Case-sensitive: the media engine refuses an upper-case scheme.
        if not url.startswith(("stun:", "stuns:")):
            raise SystemExit(f"STUN_SERVERS entry {url!r} must start with stun: or stuns:")
    servers: list[IceServer] = [IceServer(urls=(url,)) for url in stun]
    for entry in _csv("TURN_SERVERS"):
        parts = [part.strip() for part in entry.split(";", 2)]
        if len(parts) != 3 or not all(parts):
            raise SystemExit(f"TURN_SERVERS entry {entry!r} must be 'username;credential;url'")
        username, credential, url = parts
        servers.append(IceServer(urls=(url,), username=username, credential=credential))
    if servers or stun_off:
        return tuple(servers)
    return (IceServer(urls=(_DEFAULT_STUN_SERVER,)),)


def _port_range_from_env() -> tuple[int, int] | None:
    """Parse ``WEBRTC_PORT_RANGE`` (``min:max`` / ``:max`` / ``min:``) for ICE.

    Returns ``None`` when unset, letting the stack pick ephemeral ports.

    Raises:
        SystemExit: If the value is malformed, out of ``[1024, 65535]``, or inverted.
    """
    raw = os.getenv("WEBRTC_PORT_RANGE", "").strip()
    if not raw:
        return None
    if raw.count(":") != 1:
        raise SystemExit(f"WEBRTC_PORT_RANGE {raw!r} must be 'min:max', ':max', or 'min:'")
    low_str, high_str = (part.strip() for part in raw.split(":"))
    try:
        low = int(low_str) if low_str else 1024
        high = int(high_str) if high_str else 65535
    except ValueError:
        raise SystemExit(f"WEBRTC_PORT_RANGE {raw!r} has a non-integer bound") from None
    if not 1024 <= low <= high <= 65535:
        raise SystemExit(f"WEBRTC_PORT_RANGE {raw!r} out of [1024, 65535] or inverted")
    return low, high


def _ice_policy_from_env() -> IceTransportPolicy:
    """Read ``ICE_TRANSPORT_POLICY`` (``all`` default, or ``relay``).

    Raises:
        SystemExit: If the value is neither ``all`` nor ``relay``.
    """
    raw = os.getenv("ICE_TRANSPORT_POLICY", "all").strip().lower()
    try:
        return IceTransportPolicy(raw)
    except ValueError:
        raise SystemExit(f"ICE_TRANSPORT_POLICY {raw!r} must be 'all' or 'relay'") from None


def _video_codecs_from_env() -> tuple[CodecEntry, ...]:
    """Read ``WEBRTC_VIDEO_CODECS`` (comma-separated names, most preferred first).

    Defaults to ``WebRtcConfig.supported_video_codecs`` when unset. A name not
    in ``_VIDEO_CODEC_BY_NAME`` (the names ``reactor_webrtc`` recognizes at
    all) is a typo or an unsupported codec and fails fast at boot; a name it
    recognizes but this build did not compile in (e.g. hardware H264 on a
    software-only host) is accepted here and silently skipped at negotiation
    time by ``Transceiver.set_codec_preferences`` instead.

    Raises:
        SystemExit: If an entry isn't a name reactor_webrtc recognizes.
    """
    names = _csv("WEBRTC_VIDEO_CODECS")
    if not names:
        return WebRtcConfig.supported_video_codecs
    codecs: list[CodecEntry] = []
    for name in names:
        upper = name.upper()
        if upper not in _VIDEO_CODEC_BY_NAME:
            raise SystemExit(
                f"WEBRTC_VIDEO_CODECS entry {name!r} must be one of "
                f"{', '.join(sorted(_VIDEO_CODEC_BY_NAME))}"
            )
        codecs.append({"codec": upper})
    return tuple(codecs)


def _bwe_limits_from_env() -> tuple[int, int, int]:
    """Read the congestion-control bitrate limits, enforcing libwebrtc's own ordering.

    ``set_bitrate`` requires ``0 <= min <= initial <= max``; checking it here, once at
    boot, turns a misconfigured deployment into a startup failure instead of a
    ``RuntimeError`` repeated on every connection's negotiation.

    Raises:
        SystemExit: If any value is negative or the ordering does not hold.
    """
    min_kbps = int_env("WEBRTC_BWE_MIN_KBPS", WebRtcConfig.bwe_min_kbps)
    max_kbps = int_env("WEBRTC_BWE_MAX_KBPS", WebRtcConfig.bwe_max_kbps)
    initial_kbps = int_env("WEBRTC_BWE_INITIAL_KBPS", WebRtcConfig.bwe_initial_kbps)
    if not 0 <= min_kbps <= initial_kbps <= max_kbps:
        raise SystemExit(
            "WEBRTC_BWE_MIN_KBPS, WEBRTC_BWE_INITIAL_KBPS, and WEBRTC_BWE_MAX_KBPS must "
            f"satisfy 0 <= min <= initial <= max; got {min_kbps} <= {initial_kbps} <= {max_kbps}"
        )
    return min_kbps, max_kbps, initial_kbps


def _sender_limits_from_env() -> tuple[int, int]:
    """Read the per-sender bitrate bounds, checked at boot like the BWE ones.

    These bound one track's encoder, where the BWE limits bound the whole
    connection's estimate. Both must allow a rate for a stream to reach it, and
    the per-sender ceiling is the one that lifts libwebrtc's resolution-keyed
    default of 2500 kbps.

    ``0`` or less means "leave this bound at the libwebrtc default", matching how
    the rest of this config spells an absent limit. A negative is not an error
    here for that reason, but ``min`` above ``max`` is: libwebrtc refuses the
    pair, and finding out at boot beats finding out on every negotiation.

    Raises:
        SystemExit: If the ordering does not hold.
    """
    max_kbps = int_env("WEBRTC_SENDER_MAX_KBPS", WebRtcConfig.sender_max_kbps)
    min_kbps = int_env("WEBRTC_SENDER_MIN_KBPS", WebRtcConfig.sender_min_kbps)
    if min_kbps > 0 < max_kbps and min_kbps > max_kbps:
        raise SystemExit(
            "WEBRTC_SENDER_MIN_KBPS must not exceed WEBRTC_SENDER_MAX_KBPS; "
            f"got {min_kbps} > {max_kbps}"
        )
    return max_kbps, min_kbps


def _webrtc_config_from_env() -> WebRtcConfig:
    """Build the WebRTC transport config from the environment.

    The transport config object itself reads no environment; this adapter is the
    single place the outside world is translated into it.
    """
    bwe_min_kbps, bwe_max_kbps, bwe_initial_kbps = _bwe_limits_from_env()
    sender_max_kbps, sender_min_kbps = _sender_limits_from_env()
    return WebRtcConfig(
        ice_servers=_ice_servers_from_env(),
        port_range=_port_range_from_env(),
        transport_policy=_ice_policy_from_env(),
        ping_timeout=float_env("WEBRTC_CLIENT_PING_TIMEOUT_SECONDS", 20.0),
        supported_video_codecs=_video_codecs_from_env(),
        bwe_min_kbps=bwe_min_kbps,
        bwe_max_kbps=bwe_max_kbps,
        bwe_initial_kbps=bwe_initial_kbps,
        sender_max_kbps=sender_max_kbps,
        sender_min_kbps=sender_min_kbps,
        nvdec=bool_env("WEBRTC_NVDEC", False),
    )


def _apply_env(cfg: RuntimeConfig) -> RuntimeConfig:
    """Overlay the lifecycle/bind tunables from the environment onto *cfg*.

    The manifest names the model; ``HOST`` / ``PORT`` name where to bind, and
    ``ORPHAN_TIMEOUT_SECONDS`` / ``SIGTERM_GRACE_PERIOD`` / ``EXIT_TIMEOUT_SECONDS``
    tune the session, drain, and forced-exit windows. Unset variables leave the
    dataclass defaults in place.

    Raises:
        SystemExit: If ``PORT`` or a timeout is set but not numeric, or a
            drain or exit window is not a finite number of at least zero.
    """
    port_raw = os.getenv("PORT", "").strip()
    try:
        port = int(port_raw) if port_raw else cfg.port
    except ValueError:
        raise SystemExit(f"PORT {port_raw!r} must be an integer") from None
    recording = cfg.recording
    recordings_dir = os.getenv("REACTOR_RECORDINGS_DIR", "").strip()
    if recordings_dir:
        recording = dataclasses.replace(recording, recording_dir=recordings_dir)
    return dataclasses.replace(
        cfg,
        host=os.getenv("HOST", cfg.host),
        port=port,
        orphan_timeout=float_env("ORPHAN_TIMEOUT_SECONDS", cfg.orphan_timeout),
        grace_period=duration_env("SIGTERM_GRACE_PERIOD", cfg.grace_period),
        exit_timeout=duration_env("EXIT_TIMEOUT_SECONDS", cfg.exit_timeout),
        recording=recording,
    )


def _assemble(
    cfg: RuntimeConfig,
    webrtc: WebRtcConfig | None = None,
    *,
    peer_factory: WebRtcPeerFactory | None = None,
) -> Service:
    """Assemble the service from the runtime's components.

    The runner is built once and shared with the HTTP server, which the routes
    drive and the transport reports into. The WebRTC transport is mounted with
    the selected media engine, so a client can negotiate a peer connection and
    stream to and from the model. The LiveKit transport is mounted beside it
    when the runtime's ``livekit`` extra is installed, so a session can connect
    to a room. The runner's shutdown hook is wired to the
    service so a failed model load or a crashed model loop brings the whole
    process down, inside the exit deadline the service arms from the lifecycle
    timeouts, and the service's aggregate health is wired into the HTTP server
    so ``/health`` answers for every component of the process. The metrics
    registry is created
    here too, the one place that knows the identity of the process, and handed
    both to the runner that observes on it and to the HTTP server that renders
    it.

    Args:
        cfg: The configuration for this runtime process.
        webrtc: The WebRTC transport configuration; defaults to the plain
            ``WebRtcConfig``, with *cfg*'s ``webrtc_max_message_size`` as its
            largest message, when omitted (as in tests that don't exercise
            it). A config given here is used as is.
        peer_factory: The media engine to mount; defaults to the libwebrtc
            engine when omitted.

    Returns:
        A service with the runner and the HTTP server hooked on.
    """
    if peer_factory is None:
        try:
            from reactor_runtime.transport.webrtc.peer import libwebrtc_peer_factory
        except Exception as exc:
            detail = str(exc) or type(exc).__name__
            raise SystemExit(f"the libwebrtc media engine is unavailable: {detail}") from exc
        peer_factory = libwebrtc_peer_factory
    service = Service(exit_timeout=cfg.exit_timeout, grace_period=cfg.grace_period)
    metrics = RuntimeMetrics(version=_version(), model=cfg.model_ref)
    runner = Runner(cfg, metrics)
    runner.request_shutdown = service.request_shutdown
    service.add(runner)
    transports: list[TransportRouter] = [
        WebRtcRouter(
            webrtc or WebRtcConfig(max_message_size=cfg.webrtc_max_message_size),
            peer_factory,
            metrics,
        )
    ]
    if livekit_available():
        # A stream topic reaches the model over every transport, LiveKit's
        # byte streams included.
        media_inputs = {**cfg.livekit.media_inputs, **cfg.streams}
        livekit = dataclasses.replace(cfg.livekit, media_inputs=media_inputs)
        transports.append(LiveKitRouter(livekit))
    # Stopped after the runner, once the session has closed its connections, so
    # work a close left running (a room still leaving) ends before the loop does.
    # Half the exit budget: the runner's own stop runs inside the same deadline.
    service.add(Transports(transports, settle_timeout=cfg.exit_timeout / 2))
    runner.depends_on = (*runner.depends_on, Transports.name)
    service.add(
        HttpServer(
            cfg,
            runner,
            transports=transports,
            process_health=service.health,
            metrics=metrics,
        )
    )
    return service


async def serve(
    cfg: RuntimeConfig,
    webrtc: WebRtcConfig | None = None,
    *,
    peer_factory: WebRtcPeerFactory | None = None,
) -> int:
    """Run the runtime to completion: assemble the service and supervise it.

    Args:
        cfg: The configuration for this runtime process.
        webrtc: The WebRTC transport configuration; defaults to the plain
            ``WebRtcConfig``, with *cfg*'s ``webrtc_max_message_size`` as its
            largest message, when omitted. A config given here is used as is.
        peer_factory: The media engine to mount; defaults to the libwebrtc
            engine when omitted.

    Returns:
        The status the process should exit with: ``0`` for a stop that was
        asked for or a model that refused to load, non-zero for a model loop
        that crashed.

    The service's wind-down is bounded by the deadline the shutdown request
    armed. The teardown that follows this coroutine — the loop joining its
    worker threads, the interpreter joining every thread still alive — is
    bounded by a second one armed here, so the caller's exit cannot be held
    up by a thread the runtime does not own.
    """
    service = _assemble(cfg, webrtc, peer_factory=peer_factory)
    await service.run()
    service.bound_process_exit()
    return service.exit_code


def main() -> None:
    """Boot the runtime from the ``reactor.yaml`` in the working directory.

    Refuses to start when no manifest is present. The manifest's directory is
    put first on the import path so a model referenced as ``"pipeline:Model"``
    resolves to the code sitting beside it. The manifest names the model and
    the largest WebRTC message (``runtime.webrtc.max_message_size``); the bind
    address, ICE/transport configuration, lifecycle timeouts, and log level are
    read from the environment around it.

    Before it reads the manifest, it exports the secrets that the deployment
    platform mounted, so the model module sees them when it imports.

    Raises:
        SystemExit: If the mounted secrets fail a check, if no ``reactor.yaml``
            is found or an environment variable is set to a malformed value,
            and — carrying the failure status — when the runtime went down
            because its model loop crashed.
    """
    from reactor_runtime.transport.webrtc.peer import libwebrtc_peer_factory

    log.configure(level=log_level_from_env())
    # The runner re-stamps this at construction and on every move; stamping here
    # too covers the lines written before it exists — the process is up and the
    # model is not loaded, which is exactly what CREATED names and what LOADING
    # projects it to — so every record the process writes carries its lifecycle,
    # the first one included.
    log.set_state(SessionState.CREATED.name.lower(), RuntimeState.LOADING.value)
    export_secrets()
    cfg = _apply_env(load_workspace())
    webrtc = dataclasses.replace(
        _webrtc_config_from_env(), max_message_size=cfg.webrtc_max_message_size
    )
    logger.info(
        "starting reactor runtime",
        version=_version(),
        model=cfg.model_ref,
        host=cfg.host,
        port=cfg.port,
        ice_servers=[server.urls[0] for server in webrtc.ice_servers],
        port_range=webrtc.port_range,
        ice_policy=str(webrtc.transport_policy),
        max_message_size=webrtc.max_message_size,
    )
    code = asyncio.run(serve(cfg, webrtc, peer_factory=libwebrtc_peer_factory))
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
