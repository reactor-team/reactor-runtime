"""An avatar app driven on the current event loop, with every outbound sink recorded."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from reactor_runtime.apps.avatar import (
    AvatarInput,
    AvatarInterrupt,
    AvatarOutput,
    ReactorAvatarApp,
)
from reactor_runtime.apps.avatar.contract import SPEECH_RATE
from reactor_runtime.core.model import (
    ClientConnected,
    EndReason,
    SessionEnded,
    SessionStarted,
    StartingInputApplied,
    UploadedFile,
)
from reactor_runtime.core.values import (
    CommandFailure,
    CompletedStep,
    ConnId,
    InputFrame,
    MediaChunk,
    StepRefusal,
)
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.input_buffer import InputBuffer
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, MediaOps, StepEnvelope
from reactor_runtime.interface.model.contract import ModelContract

CLIENT = ConnId(1002)
SYSTEM = ConnId(0)
PORTRAIT = np.full((8, 8, 3), 200, dtype=np.uint8)


class Face(ReactorAvatarApp):
    """A fake avatar: each call returns solid frames numbered by the call, at once."""

    fps = 50
    chunk_frames = 5  # 0.1 s of video, 480 samples of speech a frame

    def load(self, config_path: Path | None) -> None:
        self.inputs: list[AvatarInput] = []
        self.interrupts: list[AvatarInterrupt] = []
        self.frames = self.chunk_frames
        self.fail: Exception | None = None
        self.hold: threading.Event | None = None
        self.rendering = threading.Event()

    def generate(self, input: AvatarInput) -> AvatarOutput:
        self.inputs.append(input)
        self.rendering.set()
        if self.hold is not None:
            self.hold.wait(5)
        if self.fail is not None:
            raise self.fail
        frames = np.full((self.frames, 8, 8, 3), input.call % 256, dtype=np.uint8)
        return AvatarOutput(frames=frames)

    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        super().on_interrupt(interrupt)
        if interrupt.call is not None:
            self.interrupts.append(interrupt)
            if self.hold is not None:
                self.hold.set()


class Harness[AppT: ReactorAvatarApp]:
    """An avatar app with its sinks recorded, its inbound queue drained, and its loop running."""

    def __init__(self, app: AppT, *, portrait: bool = True) -> None:
        self.app = app
        self.broadcasts: list[ModelMessage] = []
        self.addressed: list[tuple[Any, ...]] = []
        self.chunks: list[MediaChunk] = []
        self.reports: list[CompletedStep] = []
        self.refusals: list[StepRefusal] = []
        self.flushes: list[bool] = []
        self.flushed_tracks: list[frozenset[str] | None] = []
        app.load(None)
        if portrait:
            app._avatar.default_portrait = PORTRAIT
        app._on_loop_ready()
        app.bind_output(
            broadcast=self.broadcasts.append,
            addressed=lambda *args: self.addressed.append(args),
            media=self.chunks.append,
            media_ops=MediaOps(
                flush=self._flush, set_rate=lambda rate: None, set_depth=lambda depth: None
            ),
            step=self.reports.append,
        )
        app._bind_step_refusal(self.refusals.append)
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        app._inbound_q = self.queue
        self.tasks: list[asyncio.Task[None]] = []
        self._requests = 0

    def _flush(self, hold: bool, tracks: frozenset[str] | None) -> None:
        self.flushes.append(hold)
        self.flushed_tracks.append(tracks)

    async def start(self, *, stepped: bool = False, starting_input: bool = False) -> None:
        """Start the loops and a session; a client connects unless the session is stepped."""
        self.tasks = [
            asyncio.create_task(self.app._inbound_loop()),
            asyncio.create_task(self.app.run()),
        ]
        self.post(SessionStarted("s", stepped=stepped, starting_input=starting_input))
        if starting_input:
            # The system client sends the starting commands; it does not occupy the session.
            self.post(ClientConnected(SYSTEM, 0, system=True))
        elif not stepped:
            self.connect()
        await self.settle()

    def connect(self) -> None:
        self.post(ClientConnected(CLIENT, 1))

    def apply_starting_input(self) -> None:
        self.post(StartingInputApplied())

    def end_session(self) -> None:
        self.post(SessionEnded("s", EndReason.STOPPED))

    def post(self, item: Any) -> None:
        self.queue.put_nowait(item)

    def command(self, name: str, *, conn: ConnId = CLIENT, **args: Any) -> str:
        """Send a command as a client would; return the request id its reply carries."""
        self._requests += 1
        request_id = f"c{self._requests}"
        command = ModelContract.of(type(self.app)).validate(name, args)
        self.post(CommandEnvelope(command, conn, request_id))
        return request_id

    def set_avatar(
        self, data: bytes, mime_type: str = "image/png", description: str | None = None
    ) -> str:
        """Send ``set_avatar`` from the system client, as a starting input does."""
        self._requests += 1
        request_id = f"c{self._requests}"
        contract = ModelContract.of(type(self.app))
        args: dict[str, Any] = {"image": {"upload_id": "u"}}
        if description is not None:
            args["description"] = description
        command = contract.validate("set_avatar", args)
        upload = UploadedFile(name="portrait.png", mime_type=mime_type, data=data)
        object.__setattr__(command, "image", upload)
        self.post(CommandEnvelope(command, SYSTEM, request_id))
        return request_id

    def step(self, request_id: str, speech: npt.NDArray[np.int16] | None) -> None:
        """Request one step whose media input is *speech* on ``agent_audio``."""
        media: dict[str, Any] = {}
        if speech is not None:
            frame = InputFrame(data=speech.reshape(1, -1))
            media["agent_audio"] = [lambda frame=frame: frame]
        self.post(StepEnvelope(media_input=media, conn_id=CLIENT, request_id=request_id))

    def speak(self, stream_id: str, seconds: float, *, end: bool = True, value: int = 1000) -> None:
        """Write a reply of *seconds* to ``agent_audio`` as a stream, in 10 ms frames."""
        track = cast(InputBuffer, self.app.media.agent_audio)
        metadata = json.dumps({"stream_id": stream_id}).encode()
        for _ in range(round(seconds * 100)):
            samples = np.full((1, SPEECH_RATE // 100), value, dtype=np.int16)
            track.push(InputFrame(data=samples, metadata=metadata), CLIENT, self.session)
        if end:
            self.end(stream_id)

    def end(self, stream_id: str) -> None:
        track = cast(InputBuffer, self.app.media.agent_audio)
        ended = json.dumps({"stream_id": stream_id, "ended": True}).encode()
        empty = np.zeros((1, 0), dtype=np.int16)
        track.push(InputFrame(data=empty, metadata=ended), CLIENT, self.session)

    @property
    def session(self) -> int:
        return self.app._sessions_started

    def reply(self, request_id: str) -> Any:
        """The reply to one command: a message, a failure, or ``None`` for an acknowledgement."""
        for _, message, reply_to in self.addressed:
            if reply_to == request_id:
                return message
        raise AssertionError(f"no reply to {request_id}")

    async def replied(self, *request_ids: str) -> None:
        """Wait until each command has its reply; a portrait decodes on a thread."""
        await self.until(lambda: {r for *_, r in self.addressed} >= set(request_ids))

    def failure(self, request_id: str) -> str:
        reply = self.reply(request_id)
        assert isinstance(reply, CommandFailure), reply
        return reply.code

    def sent(self, name: str) -> list[dict[str, Any]]:
        """The data of every broadcast message called *name*, in order."""
        return [m.to_wire_format()["data"] for m in self.broadcasts if m.name == name]

    def frames(self) -> list[int]:
        """The call number each emitted frame shows, in order."""
        out: list[int] = []
        for chunk in self.chunks:
            video = chunk.bundle.tracks["main_video"].data
            out.extend(int(frame[0, 0, 0]) for frame in video)
        return out

    def audio(self) -> npt.NDArray[np.int16]:
        """Every emitted sample of ``main_audio``, in order."""
        parts = [chunk.bundle.tracks["main_audio"].data.reshape(-1) for chunk in self.chunks]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)

    async def settle(self) -> None:
        for _ in range(40):
            await asyncio.sleep(0.005)
            if self.queue.empty() and self.app._pending_step is None:
                return

    async def until(self, predicate: Callable[[], bool], within: float = 5.0) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + within
        while not predicate():
            if loop.time() > deadline:
                raise AssertionError("timed out waiting for the condition")
            await asyncio.sleep(0.005)

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.app._avatar.render_pool.shutdown(wait=False, cancel_futures=True)
