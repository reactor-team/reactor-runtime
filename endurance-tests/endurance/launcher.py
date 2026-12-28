"""Boot the runtime the way ``reactor-runtime`` does, plus a probe route.

Run as a script with the model directory as the working directory. It wraps
``build_app`` so the served app also mounts ``GET /_endurance/probe``, checks
every media pacer as it stops, then hands over to ``serve.main()``. The
published package is not changed, and importing this module changes nothing:
the route and the check exist only in a runtime started from here.
"""

from __future__ import annotations

import asyncio
import ctypes
import gc
import sys
import threading
import types
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI

import reactor_runtime.http.server as http_server
from reactor_runtime import serve
from reactor_runtime.core import ConnId, Health
from reactor_runtime.core.local_file import OwnedLocalFile
from reactor_runtime.metrics import RuntimeMetrics
from reactor_runtime.runner import Runner
from reactor_runtime.transport.router import TransportRouter

try:
    from reactor_runtime.transport.livekit import livekit_available
except ImportError:  # a runtime_ref from before the LiveKit transport

    def livekit_available() -> bool:
        """Report that this runtime has no LiveKit transport."""
        return False


_build_app = http_server.build_app

# Pacers that have been stopped, weakly: a probe re-checks the ones still alive.
_stopped_pacers: weakref.WeakSet[Any] = weakref.WeakSet()
# Stopped pacers found still reaching model output, since start.
_holding_after_stop = 0
# Whether the path of a hit has been logged: the first one per run is enough
# to show what holds the output.
_logged_a_path = False
# What the reachability walk never follows: code, frames and modules lead back
# to the model loop, which holds the newest output legitimately.
_OPAQUE = (
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.FrameType,
    types.CoroutineType,
    types.GeneratorType,
    types.ModuleType,
    type,
    threading.Thread,
)


def path_to_output(root: object, batches: list[np.ndarray]) -> list[str] | None:
    """Return how *root*'s own data reaches one of *batches*, or None if it does not.

    Walks what *root* refers to, following an array view to the array it views,
    and never through code, frames, modules or threads. The path names each
    object's type on the way, with the attribute or key that led on from it
    where one does. *batches* is held for the walk, so an id cannot be freed
    and reused by another object meanwhile.
    """
    batch_ids = {id(batch) for batch in batches}
    if not batch_ids:
        return None
    # Each object reached, by id: the object it was reached from, and how.
    parents: dict[int, tuple[object, str]] = {}
    seen: set[int] = set()
    stack = [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen or isinstance(obj, _OPAQUE):
            continue
        seen.add(id(obj))
        if id(obj) in batch_ids:
            return _describe_path(obj, parents)
        if isinstance(obj, np.ndarray):
            children = [] if obj.base is None else [obj.base]
        else:
            children = gc.get_referents(obj)
        for child in children:
            if id(child) not in seen and id(child) not in parents:
                parents[id(child)] = (obj, _edge_name(obj, child))
            stack.append(child)
    return None


def reaches_output(root: object, batches: list[np.ndarray]) -> bool:
    """Return whether *root*'s own data reaches one of *batches*."""
    return path_to_output(root, batches) is not None


def _edge_name(parent: object, child: object) -> str:
    """Name the attribute or key of *parent* that holds *child*, or ''."""
    items: Any = None
    if isinstance(parent, dict):
        items = parent.items()
    elif isinstance(getattr(parent, "__dict__", None), dict):
        items = vars(parent).items()
    for key, value in items or ():
        if value is child:
            return f".{key}" if not isinstance(parent, dict) else f"[{key!r}]"
    return ""


def _describe_path(target: object, parents: dict[int, tuple[object, str]]) -> list[str]:
    steps = [type(target).__name__]
    obj = target
    while id(obj) in parents:
        parent, edge = parents[id(obj)]
        steps.append(f"{type(parent).__name__}{edge}")
        obj = parent
    return steps[::-1]


def _install_pacer_check() -> None:
    """Check every pacer for held model output the moment it stops."""
    from reactor_runtime.transport.webrtc.pacer import MediaPacer

    stop = MediaPacer.stop

    def checked_stop(self: MediaPacer) -> None:
        global _holding_after_stop, _logged_a_path
        stop(self)
        import tracked_echo

        _stopped_pacers.add(self)
        path = path_to_output(self, tracked_echo.tracked_batches())
        if path is not None:
            _holding_after_stop += 1
            if not _logged_a_path:
                _logged_a_path = True
                # A real leak shows its holder; a false positive shows which
                # exclusion the walk is missing.
                print(
                    "endurance: a stopped pacer reaches model output via " + " -> ".join(path),
                    file=sys.stderr,
                    flush=True,
                )

    MediaPacer.stop = checked_stop


# Step file copies the runtime made, and the ones it released through close(),
# since start. The difference is every copy not released: one a step still
# holds, and one garbage collection removed because no path released it, which
# a walk of live objects cannot see.
_local_files = {"created": 0, "closed": 0}
# The ids of the copies made and not yet released, so a repeated close() counts once.
_open_local_files: set[int] = set()
_local_files_lock = threading.Lock()
_local_file_count_installed = False


def _install_local_file_count() -> None:
    """Count every step file copy the runtime makes, and every one it releases."""
    global _local_file_count_installed
    if _local_file_count_installed:
        return
    _local_file_count_installed = True
    init = OwnedLocalFile.__init__
    close = OwnedLocalFile.close

    def counted_init(self: OwnedLocalFile, source: Any) -> None:
        init(self, source)
        with _local_files_lock:
            _local_files["created"] += 1
            _open_local_files.add(id(self))

    def counted_close(self: OwnedLocalFile) -> None:
        # A copy that fails part-way closes itself before it counts as made,
        # and close() may run more than once: count each made copy once.
        with _local_files_lock:
            if id(self) in _open_local_files:
                _open_local_files.discard(id(self))
                _local_files["closed"] += 1
        close(self)

    # Swapping in the wrappers is the point; ty reads __init__ as object's overloads.
    OwnedLocalFile.__init__ = counted_init  # ty: ignore[invalid-assignment]
    OwnedLocalFile.close = counted_close


# Commands answered nowhere, as a data-topic command is, since start, by how
# they ended: run by the model's handler, or rejected (by the contract, or by
# the handler failing). The proof the runtime ran a topic packet's command.
_topic_commands = {"ran": 0, "rejected": 0}


def _install_command_count() -> None:
    """Count how each command answered nowhere ended, if this runtime has them."""
    try:
        from reactor_runtime.core import CommandFailure, ReplyRoute
    except ImportError:  # a runtime_ref from before reply routes
        return
    send_addressed = Runner._send_addressed
    reject_command = Runner._reject_command

    def answered_nowhere(runner: Runner, conn_id: ConnId, request_id: str | None) -> bool:
        return runner._reply_routes.get((conn_id, request_id or "")) is ReplyRoute.NONE

    def counted_answer(self: Runner, conn_id: ConnId, message: Any, request_id: str | None) -> None:
        # A failure goes on to _reject_command, which counts it.
        if not isinstance(message, CommandFailure) and answered_nowhere(self, conn_id, request_id):
            _topic_commands["ran"] += 1
        send_addressed(self, conn_id, message, request_id)

    def counted_rejection(
        self: Runner, conn_id: ConnId, request_id: str, code: str, detail: str
    ) -> None:
        if answered_nowhere(self, conn_id, request_id):
            _topic_commands["rejected"] += 1
        reject_command(self, conn_id, request_id, code, detail)

    Runner._send_addressed = counted_answer
    Runner._reject_command = counted_rejection


def _input_frames(runner: Runner) -> dict[str, float]:
    """Each input track's frames received this session, if this runtime counts them."""
    model_input = getattr(runner, "_model_input", None)
    if model_input is None:
        return {}
    return {name: counts["frames_received"] for name, counts in model_input.take().items()}


def _executor_threads() -> int:
    """The worker threads of the running loop's default executor, none if it has not started."""
    executor = getattr(asyncio.get_running_loop(), "_default_executor", None)
    return len(getattr(executor, "_threads", ()))


def _step_requests(runner: Runner) -> int:
    """Count the step requests whose state the runner or the model still keeps."""
    model = runner._bridge._model if runner._bridge is not None else None
    failed = getattr(model, "_failed_step_calls", {})
    return len(runner._steps.order) + len(failed)


def _input_streams(runner: Runner) -> int:
    """Count the streams clients pushed on the data channel that the runner still holds open."""
    streams = getattr(runner, "_pushed_streams", None)
    return streams.open_count if streams is not None else 0


def _open_artifacts(runner: Runner) -> int:
    """Count what is on disk of artifacts nobody submitted, and the downloads that hold one.

    The first are the folders and the copies under way. A download that never let go
    would keep its artifact on disk for good.
    """
    store = getattr(runner, "artifact_store", None)
    root = getattr(store, "root", None)
    if store is None or root is None or not root.exists():
        return 0
    unsubmitted = sum(path.suffix in {".open", ".copy"} for path in root.iterdir())
    return unsubmitted + sum(artifact.users for artifact in list(store._artifacts.values()))


def _avatar_replies(runner: Runner) -> int:
    """Count the replies, calls and cut replies a talking avatar holds, if the model is one."""
    model = runner._bridge._model if runner._bridge is not None else None
    avatar = getattr(model, "_avatar", None)
    return avatar.held if avatar is not None else 0


def _observed_states(runner: Runner) -> int:
    """Count the stamped inputs a robot model keeps, none for any other model.

    These are the states its ``observe`` messages left, the states and
    camera frames its synchronizer holds for a capture not yet joined, and
    those its history window keeps for the observations to come.
    """
    model = runner._bridge._model if runner._bridge is not None else None
    held = len(getattr(model, "_observed", ()))
    sync = getattr(model, "_sync", None)
    if sync is not None:
        held += sum(sync.stats().buffered.values())
    history = getattr(model, "_history", None)
    if history is not None:
        held += history.held()
    return held


def _connection_roles(runner: Runner) -> int:
    """Count the connections a robot model keeps a role for, none for any other model."""
    model = runner._bridge._model if runner._bridge is not None else None
    return len(getattr(model, "_roles", ()))


def _executed_reports(runner: Runner) -> int:
    """Count what a robot model keeps of its ``executed`` reports, none for any other model.

    These are the step of the newest chunk it sent, the report it waits for
    and the rows reported for the next observation.
    """
    model = runner._bridge._model if runner._bridge is not None else None
    reports = getattr(model, "_reports", None)
    return 0 if reports is None else reports.held()


def _running_episodes(runner: Runner) -> int:
    """Count the episodes a robot model keeps running, none for any other model."""
    model = runner._bridge._model if runner._bridge is not None else None
    episodes = getattr(model, "_episodes", None)
    return 1 if episodes is not None and episodes.running else 0


# The threads a recording runs for its own session; the reaper outlives sessions.
_RECORDER_THREADS = frozenset({"recording-feed", "recording-watch"})


def _recorder_threads(runner: Runner) -> int:
    """Count the recorder's per-session threads still alive while no session is recorded."""
    if runner.recorder.recording:
        return 0
    return sum(1 for thread in threading.enumerate() if thread.name in _RECORDER_THREADS)


def _live_transport_objects() -> dict[str, int]:
    from reactor_runtime.transport.step_frames import TrackDecoder, TrackEncoder
    from reactor_runtime.transport.webrtc.connection import WebRTCConnection
    from reactor_runtime.transport.webrtc.pacer import MediaPacer
    from reactor_runtime.transport.webrtc.peer import WebRTCPeer

    participant: type | None = None
    room_session: type | None = None
    if livekit_available():
        from reactor_runtime.transport.livekit.participant import ParticipantConnection
        from reactor_runtime.transport.livekit.room import RoomSession

        participant = ParticipantConnection
        room_session = RoomSession

    counts = {
        "connections": 0,
        "peers": 0,
        "pacers": 0,
        "participants": 0,
        "step_decoders": 0,
        "step_encoders": 0,
        "rooms_leaving": 0,
        "local_files": 0,
    }
    for obj in gc.get_objects():
        if isinstance(obj, WebRTCConnection):
            counts["connections"] += 1
        elif isinstance(obj, WebRTCPeer):
            counts["peers"] += 1
        elif isinstance(obj, MediaPacer):
            counts["pacers"] += 1
        elif isinstance(obj, TrackDecoder):
            counts["step_decoders"] += 1
        elif isinstance(obj, TrackEncoder):
            counts["step_encoders"] += 1
        elif participant is not None and isinstance(obj, participant):
            counts["participants"] += 1
        elif room_session is not None and isinstance(obj, room_session):
            # A room connection still open is not leaving, though it is not
            # settled either. A runtime from before room connections tracked
            # their leave counts none.
            leaving = not getattr(obj, "active", False) and not getattr(obj, "settled", True)
            counts["rooms_leaving"] += leaving
    with _local_files_lock:
        counts["local_files"] = _local_files["created"] - _local_files["closed"]
    return counts


def _malloc_trim() -> None:
    """Hand glibc's free heap back to the OS, so RSS reads live memory.

    glibc keeps freed memory cached in its arenas, and how much it keeps swings
    with the order of allocations: on a two-hour run the RSS of a healthy
    runtime swung by tens of MB between readings, which a slope fitted over it
    read as a leak. Trimmed, the same runs read within a few MB. A no-op off
    Linux, where the runtime is not run for a verdict.
    """
    if sys.platform == "linux":
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def build_app(
    runner: Runner,
    transports: list[TransportRouter],
    process_health: Callable[[], Health],
    metrics: RuntimeMetrics,
) -> FastAPI:
    """Build the runtime's app, with the probe route added."""
    app = _build_app(runner, transports, process_health, metrics)

    @app.get("/_endurance/input_frames")
    async def input_frames() -> dict[str, float]:
        # The probe collects garbage and walks every object; this is cheap
        # enough to poll while a client waits for its media to arrive.
        return _input_frames(runner)

    @app.get("/_endurance/probe")
    async def probe() -> dict[str, Any]:
        import tracked_echo

        batches = tracked_echo.tracked_batches()
        stopped_holding = sum(
            1 for pacer in list(_stopped_pacers) if reaches_output(pacer, batches)
        )
        # Released before collecting: a batch this list held would be freed by
        # its refcount afterwards, not by the collection, and go uncounted.
        del batches
        # Collect, so garbage from this cycle is counted in this cycle's
        # reading rather than whenever the next collection runs.
        gc.collect()
        _malloc_trim()
        return {
            "registered_connections": runner._connections.count,
            "client_stats_connections": len(runner._client_stats._accepted_at),
            "batches_freed_by_gc": tracked_echo.freed_by_gc(),
            "pacers_holding_after_stop": _holding_after_stop,
            "stopped_pacers_holding_now": stopped_holding,
            "live_batches": tracked_echo.alive_batches(),
            "live": {
                **_live_transport_objects(),
                "open_artifacts": _open_artifacts(runner),
            },
            "topic_commands": dict(_topic_commands),
            "input_frames": _input_frames(runner),
            "step_requests": _step_requests(runner),
            "input_streams": _input_streams(runner),
            "avatar_replies": _avatar_replies(runner),
            "observed_states": _observed_states(runner),
            "connection_roles": _connection_roles(runner),
            "executed_reports": _executed_reports(runner),
            "running_episodes": _running_episodes(runner),
            "recorder_threads": _recorder_threads(runner),
            "tasks": len(asyncio.all_tasks()),
            "executor_threads": _executor_threads(),
        }

    return app


def main() -> None:
    """Install the probe and the pacer check, then run the runtime."""
    # examples/echo, which the tracked model subclasses, and the tracked model,
    # which the probe reads and a model in another directory subclasses.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "echo"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
    # Swapping in the wrapper is the point; ty refuses any assignment to a module function.
    http_server.build_app = build_app  # ty: ignore[invalid-assignment]
    _install_pacer_check()
    _install_command_count()
    _install_local_file_count()
    serve.main()


if __name__ == "__main__":
    main()
