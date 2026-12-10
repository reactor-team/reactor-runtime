"""robot_observe_churn: the v1 churn on a robot model, the client joining and sending state."""

from __future__ import annotations

import asyncio
import importlib.util
import time
from collections.abc import Iterator
from typing import Any

import pytest

# A runtime from before robot observe (runtime_ref) has nothing for this
# scenario to test. Only a missing module skips: one that fails to import is
# a broken runtime, and fails here. Each prefix is checked in turn, because
# find_spec imports a module's parent and raises when that parent is absent;
# any() stops at the first absent prefix, before its child is looked up.
if any(
    importlib.util.find_spec(module) is None
    for module in (
        "reactor_runtime.apps",
        "reactor_runtime.apps.robot",
        "reactor_runtime.apps.robot.observe",
    )
):
    pytest.skip("this runtime has no robot observe support", allow_module_level=True)
from endurance.churn import run_churn
from endurance.harness import _FPS, SUITE_DIR, RuntimeEndpoint, RuntimeProcess, V1Client
from endurance.report import DEFAULT_OUTPUT_DIR
from google.protobuf import struct_pb2
from google.protobuf.message import DecodeError

from reactor_runtime.apps.robot.episodes import EPISODE_RUNNING, START_EPISODE
from reactor_runtime.apps.robot.executed import EXECUTED
from reactor_runtime.apps.robot.roles import ROBOT, UNKNOWN_ROLE
from reactor_runtime.apps.robot.status import (
    CLOCK_OFFSET,
    GET_ROBOT_STATUS,
)
from reactor_runtime.codes import INVALID_COMMAND
from reactor_wire.v1 import common_pb2, data_pb2, model_pb2

DESCRIPTION = (
    "One long-lived session on the tracked echo built on ReactorRobotApp. Each cycle a "
    "v1 client joins and streams until 60 frames come back, as in connection_churn_v1, "
    "and with every frame it sends an observe message carrying the frame's capture stamp "
    "and a robot state, more than the model's observe buffer holds, so the buffer fills "
    "and evicts. The model echoes a frame only once its state has joined it by stamp, so "
    "every frame back went through the robot app's camera reader and synchronizer. Its "
    "observations hold a history of three instants, so it keeps a window of recent frames "
    "and states. Every "
    "tenth frame the client also sends a malformed observe, which must be refused with "
    "invalid_command. Before its first frame the client asks for a role the model does not "
    "have, which must be refused with unknown_role, then joins as robot, which must be "
    "answered with joined in that role. It then reports its clock offset, which must be "
    "acknowledged, a malformed one, which must be refused with invalid_command, and "
    "asks for get_robot_status, which must be answered with robot_status. The model runs "
    "its policy only inside an episode, so the client starts one with start_episode, which "
    "must be answered with the episode_started of the episode, and starts it again, which "
    "must be refused with episode_running; "
    "every connection must hear episode_started before the episode's first actions, and "
    "every actions message must name that episode and its step in it; "
    "it leaves without ending it, so its leaving must end it. The model runs with trigger "
    "executed and returns a chunk of actions every step: the client answers each actions "
    "message with an executed report on its step, which must be acknowledged, and the next "
    "step waits for it. Once the client has left, the model must hold no "
    "stamped state, no input waiting to be joined and nothing in its history window "
    "(live_observed_states), no role "
    "(live_connection_roles), no chunk sent, wait or executed report "
    "(live_executed_reports) and no running episode (live_episodes)."
)

# One malformed observe per this many frames.
_REFUSAL_EVERY = 10
_REQUEST = common_pb2.MessageKind.MESSAGE_KIND_REQUEST
_NOTIFICATION = common_pb2.MessageKind.MESSAGE_KIND_NOTIFICATION


class ObserveClient(V1Client):
    """A :class:`V1Client` that joins as the robot and sends its state with every frame.

    The frame and its state are stamped alike. A valid observe must come
    back with a bodyless acknowledgment, and its ``join`` as ``robot`` as
    ``joined`` in that role; a malformed observe or a ``join`` in a role the
    model lacks must come back refused with ``invalid_command`` or
    ``unknown_role``. After joining it reports a clock offset, owed an
    acknowledgement, and a malformed one, owed ``invalid_command``, and
    asks for ``get_robot_status``, owed a ``robot_status``. It then starts an
    episode, owed its ``episode_started`` as the reply, and starts it again, owed
    ``episode_running``, and leaves without ending it. The episode it started
    is owed an ``episode_started`` notice before any ``actions`` message, and
    every ``actions`` message must name that episode's ``episode_id`` and
    carry an ``episode_step``. It answers every ``actions`` message with an
    ``executed`` report on its step, owed an acknowledgement, as a robot that
    played the chunk does. Any other answer, or none, is listed in
    :attr:`unanswered`.
    """

    def __init__(self, runtime: RuntimeEndpoint, session_id: str) -> None:
        """Create a client for *session_id*; nothing connects until :meth:`run`."""
        super().__init__(runtime, session_id)
        self._frames = 0
        # The capture stamp of the frame about to be pushed and of its state.
        self._stamp = 0
        # Request ids owed a refusal, with the error code each is owed.
        self._refusals: dict[str, str] = {}
        # Request ids of the joins as the robot, owed a joined reply.
        self._joins: set[str] = set()
        # Request ids of the status requests, owed a robot_status reply.
        self._statuses: set[str] = set()
        self._join_sent = False
        # The episode the last episode_started notice named, owed before any actions.
        self._episode_id: int | None = None

    def _on_tick(self) -> None:
        if not self._join_sent:
            # join is a connection's first command: ahead of the v1 client's own.
            self._join_sent = True
            with self._lock:
                self._pending["join"] = ("join", frozenset({"message"}))
                self._joins.add("join")
                self._pending["join-refused"] = ("join", frozenset())
                self._refusals["join-refused"] = UNKNOWN_ROLE
            # A refused join leaves the connection free to join, so it goes first.
            self._send_command("join", "join-refused", {"role": "pilot"})
            self._send_command("join", "join", {"role": ROBOT})
        super()._on_tick()
        with self._lock:
            joining = "join" in self._pending
        if joining:
            # A streamed observe runs as it arrives, ahead of a join still
            # queued, so the robot sends none until it is answered joined.
            return
        n = self._frames
        self._frames += 1
        self._stamp = time.monotonic_ns() // 1000
        if n == 0:
            with self._lock:
                self._pending["offset"] = (CLOCK_OFFSET, frozenset({None}))
                self._pending["offset-refused"] = (CLOCK_OFFSET, frozenset())
                self._refusals["offset-refused"] = INVALID_COMMAND
                self._pending["status"] = (GET_ROBOT_STATUS, frozenset({"message"}))
                self._statuses.add("status")
            self._send_command(CLOCK_OFFSET, "offset", {"offset_us": 0})
            self._send_command(CLOCK_OFFSET, "offset-refused", {"offset_us": "soon"})
            self._send_command(GET_ROBOT_STATUS, "status", {})
            with self._lock:
                # Answered with the episode_started of the episode it started.
                self._pending["episode"] = (START_EPISODE, frozenset({"message"}))
                self._pending["episode-refused"] = (START_EPISODE, frozenset())
                self._refusals["episode-refused"] = EPISODE_RUNNING
            self._send_command(START_EPISODE, "episode", {})
            self._send_command(START_EPISODE, "episode-refused", {})
        request_id = f"observe-{n}"
        with self._lock:
            # A valid observe is answered by a bodyless ack only.
            self._pending[request_id] = ("observe", frozenset({None}))
        self._send_command(
            "observe",
            request_id,
            {"capture_time_us": self._stamp, "state": {"joints": [n % 7, 0.5]}},
        )
        if n % _REFUSAL_EVERY == 0:
            request_id = f"observe-refused-{n}"
            with self._lock:
                self._pending[request_id] = ("observe", frozenset())
                self._refusals[request_id] = INVALID_COMMAND
            self._send_command("observe", request_id, {"capture_time_us": "late", "state": [n]})

    async def _push_frame(self, frame: tuple[bytes, int, int]) -> None:
        """Push a webcam frame stamped with the capture stamp its observe carries."""
        if not self._stamp:
            await super()._push_frame(frame)
            return
        bgra, width, height = frame
        # The stamp rides in the frame's trailer, which this binding appends
        # only to a frame that carries user data, so the frame carries some.
        self._camera.push_video_frame(
            bgra, width, height, user_data=b"{}", capture_time_us=self._stamp
        )
        await asyncio.sleep(1 / _FPS)

    def _on_data_message(self, data: bytes, binary: bool) -> None:
        message = data_pb2.DataServerMessage()
        try:
            message.ParseFromString(bytes(data))
        except DecodeError:
            # The base class records the undecodable frame.
            message = None
        notice = (
            message.message
            if message is not None
            and message.kind == _NOTIFICATION
            and message.WhichOneof("payload") == "message"
            else None
        )
        if notice is not None and notice.type == "episode_started":
            fields = notice.data.fields
            with self._lock:
                if "episode_id" in fields:
                    self._episode_id = int(fields["episode_id"].number_value)
                else:
                    self._failed.append("episode_started: no episode_id")
        if notice is not None and notice.type == "actions" and self._data is not None:
            fields = notice.data.fields
            step = int(fields["step"].number_value)
            with self._lock:
                episode = int(fields["episode_id"].number_value) if "episode_id" in fields else None
                if self._episode_id is None:
                    self._failed.append(f"actions (step {step}): sent before episode_started")
                elif episode != self._episode_id or "episode_step" not in fields:
                    self._failed.append(
                        f"actions (step {step}): episode {episode!r}, not the episode "
                        f"{self._episode_id} that started, or no episode_step"
                    )
            request_id = f"executed-{step}"
            with self._lock:
                self._pending[request_id] = (EXECUTED, frozenset({None}))
            self._send_command(EXECUTED, request_id, {"step": step, "rows": 1})
        super()._on_data_message(data, binary)

    def _send_command(self, name: str, request_id: str, data: dict[str, Any]) -> None:
        args = struct_pb2.Struct()
        args.update(data)
        self._data.send(
            data_pb2.DataClientMessage(
                request_id=request_id,
                kind=_REQUEST,
                command=model_pb2.Command(type=name, data=args),
            ).SerializeToString(),
            binary=True,
        )

    def _answered(self, request_id: str, payload: str | None, message: Any) -> None:
        with self._lock:
            owed = self._refusals.pop(request_id, None)
            if owed is not None and (pending := self._pending.pop(request_id, None)) is not None:
                code = message.error.code if payload == "error" else None
                if code != owed:
                    self._failed.append(
                        f"{pending[0]} ({request_id}): answered with "
                        f"{code or payload or 'nothing'}, not {owed}"
                    )
                return
            if request_id in self._joins and payload == "message":
                self._joins.discard(request_id)
                reply = message.message
                role = (
                    reply.data.fields["role"].string_value if "role" in reply.data.fields else None
                )
                if (reply.type, role) != ("joined", ROBOT):
                    self._pending.pop(request_id, None)
                    self._failed.append(
                        f"join ({request_id}): answered with {reply.type} as {role!r}, "
                        f"not joined as {ROBOT!r}"
                    )
                    return
            if request_id in self._statuses and payload == "message":
                self._statuses.discard(request_id)
                if message.message.type != "robot_status":
                    self._pending.pop(request_id, None)
                    self._failed.append(
                        f"get_robot_status ({request_id}): answered with "
                        f"{message.message.type}, not robot_status"
                    )
                    return
            if (
                request_id == "episode"
                and payload == "message"
                and message.message.type != "episode_started"
            ):
                self._pending.pop(request_id, None)
                self._failed.append(
                    f"start_episode ({request_id}): answered with "
                    f"{message.message.type}, not episode_started"
                )
                return
        super()._answered(request_id, payload, message)


@pytest.fixture
def runtime(request: pytest.FixtureRequest) -> Iterator[RuntimeProcess]:
    """A runtime serving the robot model, its log kept beside the reports."""
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    proc = RuntimeProcess(
        DEFAULT_OUTPUT_DIR / f"{request.node.name}-runtime.log",
        model_dir=SUITE_DIR / "model-robot",
    )
    try:
        proc.wait_ready()
        yield proc
    finally:
        proc.stop()


async def test_robot_observe_churn(runtime: RuntimeProcess) -> None:
    """Drop every stamped state a robot client sent once it has left, every time."""
    await run_churn(
        runtime, test_name="robot-observe-churn", description=DESCRIPTION, client=ObserveClient
    )
