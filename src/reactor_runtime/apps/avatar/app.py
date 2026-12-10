"""ReactorAvatarApp: a talking avatar that lip-syncs to streamed speech.

A model subclasses :class:`ReactorAvatarApp`, declares its pacing, and writes
``load()`` and ``generate()``. The class runs everything else: the replies
arriving on ``agent_audio``, what each call renders, the render thread, pairing
frames with their speech, the playout clock, interrupts, the playback reports,
the portrait, the controls, stepped sessions, and the split with a model
server.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import inspect
import json
import math
import os
import time
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, cast

import av
import numpy as np
import numpy.typing as npt

from reactor_runtime.apps.avatar.contract import (
    SPEECH_RATE,
    AvatarControls,
    AvatarFailed,
    AvatarInput,
    AvatarInterrupt,
    AvatarMedia,
    AvatarOutput,
    AvatarSpeech,
    AvatarState,
    CallKind,
    PlaybackFinished,
    PlaybackStarted,
)
from reactor_runtime.apps.avatar.planner import Pacing, Plan, Planner
from reactor_runtime.apps.avatar.portrait import PortraitError, decode_portrait, load_portrait
from reactor_runtime.apps.avatar.utterances import Block, Replies, Reply
from reactor_runtime.core.fields import InputField
from reactor_runtime.core.model import (
    ReactorEvent,
    SessionEnded,
    SessionStarted,
    StartingInputApplied,
    UploadedFile,
)
from reactor_runtime.core.values import InputFrame
from reactor_runtime.interface.app.reactor_app import ReactorApp, _fps_is_author_pinned
from reactor_runtime.interface.app.step_completed import StepCompleted
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.events.decorators import event
from reactor_runtime.interface.events.errors import CommandError
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.input_buffer import InputBuffer, ReadMode
from reactor_runtime.interface.internal.reactor_core import StepEnvelope
from reactor_runtime.log import get_logger
from reactor_runtime.model_server.client import ModelClient
from reactor_runtime.model_server.config import SOCKET_ENV
from reactor_runtime.model_server.errors import ModelServerLost, StepUnanswered

logger = get_logger(__name__)

PUMP_INTERVAL_S = 0.01
"""How often arriving speech is moved out of ``agent_audio`` into its replies, in seconds."""

REPORT_INTERVAL_S = 0.02
"""How often the playback reports and ``avatar_state`` are checked against the clock, in seconds."""

_LIVEKIT_AVATAR_PROTOCOL: dict[str, Any] = {
    "livekit": {
        "rpc": [
            {"method": "lk.clear_buffer", "command": "clear_buffer"},
            {"method": "lk.playback_started", "message": "playback_started"},
            {"method": "lk.playback_finished", "message": "playback_finished"},
        ],
        "topics": ["avatar"],
        "media_inputs": {"lk.audio_stream": "agent_audio"},
    },
}

# What ends the model loop rather than the session's rendering: the model
# server is gone, or did not answer. The session runtime goes down with it.
_LOST_MODEL = (ModelServerLost, StepUnanswered)


@dataclass(frozen=True)
class _Shown:
    """A call on the playout clock: when it plays, what it renders, and with which controls."""

    start: float
    kind: CallKind
    controls: dict[str, Any]


@dataclass
class _Call:
    """One ``generate()`` call in flight, and what landing it needs."""

    input: AvatarInput
    # The call's speech at 24 kHz, zero-padded to a full call.
    speech: npt.NDArray[np.int16]
    # How much of ``speech`` is the reply's; the rest is padding.
    speech_samples: int
    reply: Reply | None
    session: _Session
    # The interrupt count when the call was planned: an interrupt since drops
    # a call that carries speech.
    epoch: int
    controls: dict[str, Any]
    elapsed: float = 0.0


@dataclass
class _Session:
    """Everything one session keeps."""

    stepped: bool
    planner: Planner
    portrait: npt.NDArray[np.uint8] | None
    replies: Replies = field(default_factory=Replies)
    portrait_sent: bool = False
    calls: int = 0
    failed: bool = False
    rendering: _Call | None = None
    preroll: tuple[_Call, asyncio.Future[AvatarOutput]] | None = None
    shown: deque[_Shown] = field(default_factory=deque)
    on_screen: tuple[str, dict[str, Any]] | None = None
    warned_unstreamed: bool = False


class _AvatarLoop:
    """The avatar's loop state and logic, kept off the app so a model's names stay its own."""

    def __init__(self, app: ReactorAvatarApp) -> None:
        cls = type(app)
        self.app = app
        self.pacing = Pacing(
            fps=round(cls.fps),
            frames_per_call=cast(int, cls.frames_per_call),
            speech_lead_s=cls.speech_lead_s,
            listen_after_s=cls.listen_after_s,
        )
        self.clock: Callable[[], float] = time.monotonic
        self.client: ModelClient[AvatarInput, AvatarOutput] | None = None
        self.default_portrait = _default_portrait(cls)
        self.render_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="avatar-render")
        self.session: _Session | None = None
        # Bumped by every interrupt and session boundary; a call planned
        # before the latest one lands to no effect.
        self.epoch = 0
        self.wake = asyncio.Event()

    @property
    def held(self) -> int:
        """How many replies and calls the class holds for the current session."""
        s = self.session
        if s is None:
            return 0
        return len(s.replies) + (s.rendering is not None) + (s.preroll is not None)

    def loop_ready(self) -> None:
        self.wake = asyncio.Event()

    def connect(self) -> None:
        """Connect to the model server, as the application half of a split."""
        if SOCKET_ENV not in os.environ:
            raise RuntimeError(
                f"{type(self.app).__name__} writes no generate(), so it runs as the application "
                "half of a split: name its model server under runtime.model_server in reactor.yaml."
            )
        self.client = ModelClient.connect(on_lost=self.app.crash)

    # -- sessions ---------------------------------------------------------------

    async def start_session(self, event: SessionStarted) -> None:
        """Start the session's state, reset the model server's slot, and render its first call."""
        self.epoch += 1
        s = _Session(
            stepped=event.stepped,
            planner=Planner(self.pacing, self.clock()),
            portrait=self.default_portrait,
        )
        # The state a session starts in is not a change, so it is not sent; a
        # client that wants it asks with get_state.
        s.on_screen = ("silent", self._controls())
        self.session = s
        if self.client is not None:
            reset = functools.partial(self.client.reset, session_id=event.session_id)
            await asyncio.get_running_loop().run_in_executor(self.render_pool, reset)
        if not event.starting_input:
            self._preroll(s)

    def starting_input_applied(self) -> None:
        s = self.session
        if s is not None:
            self._preroll(s)

    async def end_session(self) -> None:
        """Drop the session, and wait for the call still rendering.

        The next session's hooks therefore never run while a call renders.
        """
        s = self.session
        if s is None:
            return
        self.epoch += 1
        self.session = None
        if s.preroll is not None:
            _, future = s.preroll
            s.preroll = None
            await asyncio.gather(future, return_exceptions=True)
        await asyncio.get_running_loop().run_in_executor(self.render_pool, _nothing)
        cast(InputBuffer, self.app.media.agent_audio).clear()
        self._wake()

    def set_portrait(self, portrait: npt.NDArray[np.uint8]) -> None:
        s = self.session
        if s is not None:
            s.portrait = portrait
            s.portrait_sent = False
            self._wake()

    def user_speaking(self, speaking: bool) -> None:
        s = self.session
        if s is not None:
            s.planner.user_speaking = speaking
            self._wake()

    def state_message(self) -> AvatarState:
        s = self.session
        if s is not None and s.on_screen is not None:
            state, controls = s.on_screen
            return AvatarState(state=state, controls=controls)
        return AvatarState(state="silent", controls=self._controls())

    # -- the streamed loop ------------------------------------------------------

    async def stream(self, live: Callable[[], bool]) -> None:
        """Plan, render and land calls while the gate stays open."""
        s = self.session
        if s is None or s.stepped:
            return
        loop = asyncio.get_running_loop()
        tasks = [loop.create_task(self._pump(s)), loop.create_task(self._report(s))]
        try:
            while live() and s is self.session and not s.failed:
                if s.preroll is not None:
                    call, future = s.preroll
                    s.preroll = None
                else:
                    planned = await self._next_call(s, live)
                    if planned is None:
                        continue
                    call, future = planned, self._start_render(planned)
                output = await self._finish_render(call, future)
                if output is not None:
                    await self._land(call, output)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _next_call(self, s: _Session, live: Callable[[], bool]) -> _Call | None:
        """The next call to render, or ``None`` when the loop must check the gate first."""
        now = self.clock()
        self._drain(s, now)
        plan = s.planner.next(s.replies, now)
        if plan is None:
            await self._sleep(s.planner.wait(now))
            return None
        if s.portrait is None:
            await self._fail(
                s,
                "no_portrait: set one with set_avatar in the starting input, or declare "
                "default_portrait",
            )
            return None
        return self._make_call(s, plan)

    def _preroll(self, s: _Session) -> None:
        """Start rendering the session's first call before any client connects."""
        if s.stepped or s.preroll is not None or s.calls or s.portrait is None:
            return
        call = self._make_call(s, Plan("silent"))
        s.preroll = (call, self._start_render(call))

    def _make_call(self, s: _Session, plan: Plan) -> _Call:
        """Take the speech a plan carries and build the call's input."""
        call_samples = self.pacing.call_samples
        speech = np.zeros(call_samples, dtype=np.int16)
        taken = 0
        if plan.reply is not None:
            reply_speech = plan.reply.take(call_samples)
            taken = reply_speech.size
            speech[:taken] = reply_speech
            plan.reply.rendering += taken
        next_speech = None
        if self.app.lookahead:
            upcoming = s.replies.next_speech()
            peeked = upcoming.peek(call_samples) if upcoming is not None else speech[:0]
            next_speech = np.zeros(call_samples, dtype=np.int16)
            next_speech[: peeked.size] = peeked
        controls = self._controls()
        return _Call(
            input=self._input(s, speech, next_speech, plan.kind),
            speech=speech,
            speech_samples=taken,
            reply=plan.reply,
            session=s,
            epoch=self.epoch,
            controls=controls,
        )

    def _input(
        self,
        s: _Session,
        speech: npt.NDArray[np.int16],
        next_speech: npt.NDArray[np.int16] | None,
        kind: CallKind,
    ) -> AvatarInput:
        """Build one call's input, and count the call against the session."""
        state = self.app.state if isinstance(self.app.state, AvatarControls) else AvatarControls()
        portrait = s.portrait if not s.portrait_sent else None
        s.portrait_sent = True
        call = s.calls
        s.calls += 1
        return AvatarInput(
            call=call,
            audio=self._at_model_rate(speech),
            next_audio=None if next_speech is None else self._at_model_rate(next_speech),
            kind=kind,
            portrait=portrait,
            controls=copy.copy(state),
        )

    def _at_model_rate(self, speech: npt.NDArray[np.int16]) -> npt.NDArray[np.int16]:
        rate = self.app.sample_rate
        if rate == SPEECH_RATE:
            return speech
        return _resample(speech, SPEECH_RATE, rate, speech.size * rate // SPEECH_RATE)

    def _start_render(self, call: _Call) -> asyncio.Future[AvatarOutput]:
        call.session.rendering = call
        call.elapsed = time.perf_counter()
        loop = asyncio.get_running_loop()
        return loop.run_in_executor(self.render_pool, self.app.generate, call.input)

    async def _finish_render(
        self, call: _Call, future: asyncio.Future[AvatarOutput]
    ) -> npt.NDArray[np.uint8] | None:
        """Wait for a call to render; the frames, or ``None`` when the model failed."""
        s = call.session
        try:
            output = await future
            frames = _checked_frames(output, self.pacing.frames_per_call)
        except _LOST_MODEL:
            raise
        except Exception as error:
            await self._fail(s, f"{type(error).__name__}: {error}", error)
            return None
        finally:
            if s.rendering is call:
                s.rendering = None
        call.elapsed = time.perf_counter() - call.elapsed
        s.planner.rendered(call.elapsed)
        return frames

    async def _land(self, call: _Call, frames: npt.NDArray[np.uint8]) -> None:
        """Pair a call's frames with their speech, put it on the clock, emit and report it."""
        s = call.session
        reply = call.reply
        if reply is not None:
            reply.rendering -= call.speech_samples
        if s is not self.session or (reply is not None and call.epoch != self.epoch):
            return
        n = int(frames.shape[0])
        used = min(n * self.pacing.samples_per_frame, self.pacing.call_samples)
        speech_used = min(call.speech_samples, used)
        if reply is not None and call.speech_samples > used:
            # The call showed less than the speech it took: the rest leads the next call.
            reply.give_back(call.speech[used : call.speech_samples])
        if not n:
            return
        now = self.clock()
        opens_reply = reply is not None and not reply.blocks
        start, cut = s.planner.place(now, n, speech=speech_used > 0, opens_reply=opens_reply)
        if cut:
            # Only silent frames were queued ahead of the reply: drop them so it plays now.
            self.app.output.flush(hold=True)
        if reply is not None and speech_used:
            reply.blocks.append(Block(start, speech_used / SPEECH_RATE))
        s.shown.append(_Shown(start, call.input.kind, call.controls))
        out = AvatarMedia(main_video=frames, main_audio=call.speech[:used].reshape(1, -1))
        await self.app.emit(out)
        await self.app.complete_step(StepCompleted(output=out, elapsed=call.elapsed))

    async def _fail(self, s: _Session, reason: str, error: BaseException | None = None) -> None:
        """Stop rendering for the session and tell its clients why; the runtime stays up."""
        if s is not self.session or s.failed:
            return
        logger.error("the avatar renders nothing more this session", reason=reason, exc_info=error)
        s.failed = True
        self.app.output.flush(hold=True)
        await self.app.send(AvatarFailed(reason=reason))

    # -- speech in --------------------------------------------------------------

    async def _pump(self, s: _Session) -> None:
        """Move arriving speech into its replies while the gate is open."""
        while True:
            if self._drain(s, self.clock()):
                self._wake()
            await asyncio.sleep(PUMP_INTERVAL_S)

    def _drain(self, s: _Session, now: float) -> int:
        """Move the speech that arrived on ``agent_audio`` into its replies; count the frames."""
        track = cast(InputBuffer, self.app.media.agent_audio)
        frames = track.try_read(track.available, mode=ReadMode.FIFO) if track.available else None
        for frame in frames or []:
            self._receive(s, frame)
        s.replies.forget_stale(now)
        return len(frames or [])

    def _receive(self, s: _Session, frame: InputFrame) -> None:
        info = _metadata(frame.metadata)
        stream_id = info.get("stream_id")
        if not isinstance(stream_id, str):
            if not s.warned_unstreamed:
                s.warned_unstreamed = True
                logger.warning(
                    "dropping agent_audio frames that carry no stream id: the avatar takes each "
                    "reply as a stream, not from a live track"
                )
            return
        if info.get("ended"):
            s.replies.end(stream_id, self.clock())
            return
        samples = np.ascontiguousarray(frame.data, dtype=np.int16).reshape(-1)
        s.replies.receive(stream_id, samples)

    # -- interrupts and reports -------------------------------------------------

    async def interrupt(self) -> None:
        """Cut the reply playing, drop the speech not yet played, and report it once.

        The reports the clock already passed go first. Every reply is marked
        cleared before the first await, so a second interrupt or the report
        loop landing meanwhile sends nothing more for it.
        """
        s = self.session
        if s is None or s.stepped:
            return
        now = self.clock()
        self._drain(s, now)
        natural = self._due(s, now)
        active = s.replies.active()
        playing = next((r for r in active if r.blocks), active[0] if active else None)
        rendering = s.rendering
        speech_rendering = rendering is not None and rendering.reply is not None
        if playing is None and not speech_rendering:
            await self._send_all(natural)
            return
        position = playing.position(now) if playing is not None else 0.0
        for reply in s.replies:
            if not reply.finished_reported:
                reply.cleared = True
                reply.drop()
        for reply in active:
            reply.finished_reported = True
        self.epoch += 1
        self.app.output.flush(hold=True)
        s.planner.interrupted(now)
        while s.shown and s.shown[-1].start > now:
            s.shown.pop()
        self._wake()
        if rendering is not None and speech_rendering:
            try:
                self.app.on_interrupt(AvatarInterrupt(call=rendering.input.call))
            except Exception:
                logger.exception("on_interrupt() raised")
        await self._send_all(natural)
        if playing is not None:
            await self.app.send(
                PlaybackFinished(playback_position=round(position, 3), interrupted=True)
            )

    async def _report(self, s: _Session) -> None:
        """Send the playback reports and ``avatar_state`` as the clock passes them."""
        while True:
            try:
                await self._send_all(self._due(s, self.clock()))
            except Exception:
                logger.exception("sending the avatar's playback reports failed")
            await asyncio.sleep(REPORT_INTERVAL_S)

    def _due(self, s: _Session, now: float) -> list[ModelMessage]:
        """The reports and the state change the clock has passed, marked sent."""
        due: list[ModelMessage] = []
        for reply in s.replies:
            if reply.cleared or reply.finished_reported or not reply.blocks:
                continue
            if not reply.started_reported and now >= reply.blocks[0].start:
                reply.started_reported = True
                due.append(PlaybackStarted())
            finish = reply.finish_at()
            if finish is not None and now >= finish:
                reply.finished_reported = True
                due.append(
                    PlaybackFinished(
                        playback_position=round(reply.received / SPEECH_RATE, 3),
                        interrupted=False,
                    )
                )
        state = self._on_screen(s, now)
        if state is not None and state != s.on_screen:
            s.on_screen = state
            due.append(AvatarState(state=state[0], controls=state[1]))
        return due

    def _on_screen(self, s: _Session, now: float) -> tuple[str, dict[str, Any]] | None:
        """What plays at *now*: the state and the controls of the call on screen."""
        current: _Shown | None = None
        while s.shown and s.shown[0].start <= now:
            current = s.shown.popleft()
        if current is None:
            return s.on_screen
        s.shown.appendleft(current)
        speaking = any(b.start <= now < b.start + b.seconds for r in s.replies for b in r.blocks)
        if speaking:
            return "speaking", current.controls
        return ("listening" if current.kind == "listening" else "silent"), current.controls

    async def _send_all(self, messages: list[ModelMessage]) -> None:
        for message in messages:
            await self.app.send(message)

    # -- stepped sessions -------------------------------------------------------

    def take_clip(self) -> npt.NDArray[np.int16]:
        """Take every sample a step request wrote to ``agent_audio``, in order."""
        track = cast(InputBuffer, self.app.media.agent_audio)
        frames = track.try_read(track.available, mode=ReadMode.FIFO) if track.available else None
        parts = [np.asarray(f.data, dtype=np.int16).reshape(-1) for f in frames or []]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int16)

    def clip_refusal(self, clip: npt.NDArray[np.int16]) -> str | None:
        """Why a step request cannot render, or ``None`` when it can."""
        s = self.session
        if s is None:
            return "no session is running"
        if not clip.size:
            return "agent_audio holds no speech: send the clip in the request's media_input"
        if s.portrait is None:
            return (
                "no portrait: set one with set_avatar in the starting input, or declare "
                "default_portrait"
            )
        return None

    async def render_clip(self, clip: npt.NDArray[np.int16]) -> StepCompleted:
        """Render a step request's speech call after call, as one result."""
        s = self.session
        assert s is not None
        loop = asyncio.get_running_loop()
        call_samples = self.pacing.call_samples
        spf = self.pacing.samples_per_frame
        frames: list[npt.NDArray[np.uint8]] = []
        audio: list[npt.NDArray[np.int16]] = []
        elapsed = 0.0
        pending = clip
        while pending.size:
            speech_samples = min(call_samples, pending.size)
            speech = np.zeros(call_samples, dtype=np.int16)
            speech[:speech_samples] = pending[:speech_samples]
            next_speech = None
            if self.app.lookahead:
                ahead = pending[call_samples : 2 * call_samples]
                next_speech = np.zeros(call_samples, dtype=np.int16)
                next_speech[: ahead.size] = ahead
            input = self._input(s, speech, next_speech, "speech")
            started = time.perf_counter()
            try:
                output = await loop.run_in_executor(self.render_pool, self.app.generate, input)
                rendered = _checked_frames(output, self.pacing.frames_per_call)
            except _LOST_MODEL:
                raise
            except Exception as error:
                return StepCompleted(error=f"{type(error).__name__}: {error}", elapsed=elapsed)
            elapsed += time.perf_counter() - started
            if not rendered.shape[0]:
                return StepCompleted(error="generate() returned no frames", elapsed=elapsed)
            # The call the clip ends in keeps only the frames its speech fills.
            n = min(int(rendered.shape[0]), -(-speech_samples // spf))
            used = min(n * spf, call_samples)
            frames.append(rendered[:n])
            audio.append(speech[:used])
            pending = pending[min(speech_samples, used) :]
        try:
            video = np.concatenate(frames)
        except ValueError:
            return StepCompleted(error="the frames changed size within the clip", elapsed=elapsed)
        count = int(video.shape[0])
        out = AvatarMedia(main_video=video, main_audio=np.concatenate(audio).reshape(1, -1))
        return StepCompleted(
            output=out,
            data={"frames": count, "seconds": round(count / self.pacing.fps, 3)},
            elapsed=elapsed,
        )

    # -- helpers ----------------------------------------------------------------

    def _controls(self) -> dict[str, Any]:
        state = self.app.state
        if not isinstance(state, AvatarControls):
            state = AvatarControls()
        return {name: _shown_value(getattr(state, name)) for name in type(state)._public_fields}

    async def _sleep(self, seconds: float) -> None:
        """Wait *seconds*, or until something wakes the loop."""
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(seconds):
                await self.wake.wait()
        self.wake.clear()

    def _wake(self) -> None:
        self.wake.set()


class ReactorAvatarApp(ReactorApp):
    """A talking avatar: speech goes in, the face saying it comes out. Experimental.

    Subclass it, declare ``fps`` and ``frames_per_call``, and write ``load()``
    and ``generate()``. Each ``generate()`` call gets a fixed length of speech
    and returns the frames of the face saying it::

        class Talker(ReactorAvatarApp):
            fps = 16
            frames_per_call = 16
            default_portrait = "portrait.jpg"

            def load(self, config_path):
                self.engine = TalkerEngine(config_path)

            def generate(self, input: AvatarInput) -> AvatarOutput:
                if input.portrait is not None:
                    self.engine.bind(input.portrait)
                return AvatarOutput(frames=self.engine.render(input.audio))

            @session_started
            async def fresh_engine(self):
                self.engine.reset()

    The class serves the avatar contract on every transport:

    - **Tracks:** speech in on ``agent_audio`` (24 kHz mono, one stream per
      reply), the face on ``main_video`` and the speech with it on
      ``main_audio``. Over WebRTC a client pushes each reply as a stream; in a
      LiveKit room a participant sends it as a byte stream on
      ``lk.audio_stream``. Frames that carry no stream id, from a live track,
      are dropped: the class never guesses where a reply ends.
    - **Commands:** ``set_avatar`` (the portrait, in the starting input only),
      ``set_action`` and a ``set_<field>`` per control, ``clear_buffer``,
      ``user_speaking_state`` and ``get_state``.
    - **Messages:** ``playback_started``, ``playback_finished``,
      ``avatar_state`` and ``avatar_failed``.
    - **LiveKit:** :attr:`manifest` maps the LiveKit avatar protocol, so the
      model's ``reactor.yaml`` needs no ``runtime.livekit`` block.

    Replies play strictly in arrival order. ``generate()`` runs on one render
    thread, so commands land while it renders. A session's first call renders
    when the session starts, so its first frame is ready when a client joins.

    Experimental: this class and its contract may change in a minor release.

    Class attributes:
        fps: Required. The playout rate, in frames per second. 24,000 and
            :attr:`sample_rate` must both be whole multiples of it.
        frames_per_call: Required. The most frames one ``generate()`` call
            returns.
        sample_rate: The rate ``generate()`` gets speech at, in Hz; 24,000 by
            default. Speech arrives at 24 kHz and is resampled to it.
        lookahead: Whether each call also gets the next call's speech in
            :attr:`AvatarInput.next_audio`. ``False`` by default.
        default_portrait: The portrait a session starts from without
            ``set_avatar``: an image path relative to the folder of the
            module that defines the class. ``None`` by default; a session with
            neither sends ``avatar_failed`` and renders nothing.
        speech_lead_s: The most speech rendered ahead of playout, in seconds;
            1.5 by default. More rides out a slow call; less drops less
            rendered speech on an interrupt.
        listen_after_s: Seconds of silence after speech before the avatar
            listens; 1.0 by default.
        buffer_size: Left unset, enough frames for ``speech_lead_s`` of video
            and two calls, so a call is handed over without waiting.

    The model-server split:
        A class that writes no ``generate()`` is the application half of a
        split: ``load()`` connects to the model server ``reactor.yaml`` names
        under ``runtime.model_server``, each call goes to it with
        :meth:`ModelClient.step`, each interrupt with
        :meth:`ModelClient.signal`, and each session start resets the
        session's slot. The model half is a plain
        ``ModelServer[AvatarInput, AvatarOutput]``. Such a class that writes
        its own ``load()`` calls ``super().load(config_path)``.

    Raises:
        TypeError: When a subclass is defined with a setting of the wrong type
            or range, or instantiated without ``fps`` or ``frames_per_call``.
    """

    media: AvatarSpeech
    state: AvatarControls

    frames_per_call: ClassVar[int | None] = None
    sample_rate: ClassVar[int] = SPEECH_RATE
    lookahead: ClassVar[bool] = False
    default_portrait: ClassVar[str | None] = None
    speech_lead_s: ClassVar[float] = 1.5
    listen_after_s: ClassVar[float] = 1.0

    manifest: ClassVar[Mapping[str, Any]] = _LIVEKIT_AVATAR_PROTOCOL

    _avatar: _AvatarLoop

    def __init_subclass__(cls, **kwargs: object) -> None:
        _check_settings(cls)
        super().__init_subclass__(**kwargs)

    def __init__(self) -> None:
        super().__init__()
        cls = type(self)
        _require_settings(cls)
        if cls.buffer_size is None:
            frames_per_call = cast(int, cls.frames_per_call)
            cls.buffer_size = math.ceil(cls.fps * cls.speech_lead_s) + 2 * frames_per_call
        self._avatar = _AvatarLoop(self)

    def load(self, config_path: Path | None) -> None:
        """Connect to the model server, for a class that writes no ``generate()``.

        A model that runs in one process overrides this to load its weights.
        """
        if type(self).generate is ReactorAvatarApp.generate:
            self._avatar.connect()

    def generate(self, input: AvatarInput, /) -> AvatarOutput:
        """Render one call: the frames of the face saying ``input.audio``.

        Runs on the class's render thread, one call at a time, while commands
        land on the model's loop. Raise to fail the session: it sends
        ``avatar_failed``, holds its last frame and renders nothing more until
        it ends. The default sends the call to the model server.

        Args:
            input: The call to render.

        Returns:
            The rendered frames, at most ``frames_per_call``.
        """
        client = self._avatar.client
        if client is None:
            raise NotImplementedError(
                f"{type(self).__name__} must define generate(), or run as the application half "
                "of a split with runtime.model_server in reactor.yaml."
            )
        return client.step(input)

    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        """Hear that an interrupt cut the call now rendering, to stop it early.

        Called on the model's loop while ``generate()`` runs on the render
        thread, once per interrupt that lands during a call that carries
        speech. The call's result is dropped whatever it returns, so a model
        that cannot stop early ignores this; one that can returns from
        ``generate()`` sooner, with any frames, none included. The default
        sends the interrupt to the model server's ``signal()``.
        """
        client = self._avatar.client
        if client is not None:
            client.signal(interrupt)

    # -- commands -------------------------------------------------------------

    @event(
        name="set_avatar",
        description=(
            "Set the portrait the avatar renders, for the whole session. Only the session's "
            "starting input can send it. Fails with `not_allowed` from any other client, "
            "`unsupported_media` when the upload is not an image, `undecodable_image` when it "
            "does not decode, and `image_too_large` above 50 megapixels."
        ),
    )
    async def set_avatar(
        self,
        image: UploadedFile = InputField(
            moderate=True, description="The portrait: one face, frontal."
        ),
        client: ClientInfo | None = None,
    ) -> None:
        """Decode the upload and make it the session's portrait."""
        if client is None or not client.system:
            raise CommandError(
                "not_allowed", "Only the session's starting input sets the portrait."
            )
        try:
            portrait = await asyncio.to_thread(decode_portrait, image.data, image.mime_type)
        except PortraitError as error:
            raise CommandError(error.code, f"{image.name}: {error}") from error
        self._avatar.set_portrait(portrait)

    @event(
        name="clear_buffer",
        description=(
            "Stop the reply playing now and drop the speech not yet played. The sound stops and "
            "the last frame holds; `playback_finished` follows with `interrupted` true and how "
            "far the reply played. Speech of a cut reply still arriving is dropped."
        ),
    )
    async def clear_buffer(self) -> None:
        """Interrupt the avatar."""
        await self._avatar.interrupt()

    @event(
        name="user_speaking_state",
        description="Whether the user is talking. While `speaking`, the avatar listens.",
    )
    def user_speaking_state(
        self,
        state: str = InputField(choices=["speaking", "idle"], description="`speaking` or `idle`."),
    ) -> None:
        """Keep whether the user is talking, for the calls planned next."""
        self._avatar.user_speaking(state == "speaking")

    @event(name="get_state", description="Answer with `avatar_state`: what the avatar shows now.")
    def get_state(self) -> AvatarState:
        """Answer with what the avatar shows now."""
        return self._avatar.state_message()

    # -- the runtime's seams ----------------------------------------------------

    def _on_loop_ready(self) -> None:
        super()._on_loop_ready()
        self._avatar.loop_ready()

    async def _dispatch_reactor_event(self, event: ReactorEvent) -> None:
        if isinstance(event, SessionEnded):
            await self._avatar.end_session()
        await super()._dispatch_reactor_event(event)
        if isinstance(event, SessionStarted):
            await self._avatar.start_session(event)
        elif isinstance(event, StartingInputApplied):
            self._avatar.starting_input_applied()

    async def _run_streamed(self) -> None:
        drops = self._gate_drops
        await self._avatar.stream(lambda: self._live.is_set() and self._gate_drops == drops)

    async def _run_requested_step(self, request: StepEnvelope) -> None:
        async with self._step_lock:
            session = self._sessions_started
            self._write_step_media(request, session)
            clip = self._avatar.take_clip()
            refusal = self._avatar.clip_refusal(clip)
            if refusal is not None:
                self._refuse_step(request, session, refusal)
                return
            accepted = self._accept_step(request)
            report = await self._avatar.render_clip(clip)
        report, files = await self._take_returned_files(report)
        self._report_step(report, session, request=accepted, files=files)


def _check_settings(cls: type[ReactorAvatarApp]) -> None:
    """Refuse a setting the class defines with the wrong type or range."""
    defined = vars(cls)
    if "frames_per_call" in defined and not _positive_int(defined["frames_per_call"]):
        raise TypeError(f"{cls.__name__}.frames_per_call must be a positive int")
    if "sample_rate" in defined and not _positive_int(defined["sample_rate"]):
        raise TypeError(f"{cls.__name__}.sample_rate must be a positive int")
    if "lookahead" in defined and not isinstance(defined["lookahead"], bool):
        raise TypeError(f"{cls.__name__}.lookahead must be a bool")
    if "default_portrait" in defined and not isinstance(defined["default_portrait"], str | None):
        raise TypeError(f"{cls.__name__}.default_portrait must be a path string or None")
    for name in ("speech_lead_s", "listen_after_s"):
        value = defined.get(name, 0.0)
        if (
            not isinstance(value, int | float)
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            raise TypeError(f"{cls.__name__}.{name} must be a finite number of seconds")
        if value < 0 or (name == "speech_lead_s" and name in defined and value == 0):
            raise TypeError(f"{cls.__name__}.{name} must be above 0")


def _require_settings(cls: type[ReactorAvatarApp]) -> None:
    """Refuse a class that leaves out ``fps`` or ``frames_per_call``, or whose rates do not fit."""
    if not _fps_is_author_pinned(cls):
        raise TypeError(f"{cls.__name__} must declare fps, its playout rate")
    if cls.frames_per_call is None:
        raise TypeError(f"{cls.__name__} must declare frames_per_call")
    fps = cls.fps
    if fps <= 0 or fps != round(fps):
        raise TypeError(f"{cls.__name__}.fps must be a whole number of frames per second")
    for rate in (SPEECH_RATE, cls.sample_rate):
        if rate % round(fps):
            raise TypeError(
                f"{cls.__name__}: {rate} Hz is not a whole number of samples per frame at "
                f"{round(fps)} fps"
            )


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _default_portrait(cls: type[ReactorAvatarApp]) -> npt.NDArray[np.uint8] | None:
    """Load the class's ``default_portrait``, relative to the folder of its module."""
    if cls.default_portrait is None:
        return None
    path = Path(cls.default_portrait)
    if not path.is_absolute():
        path = Path(inspect.getfile(cls)).parent / path
    try:
        return load_portrait(path)
    except (OSError, PortraitError) as error:
        raise ValueError(f"{cls.__name__}.default_portrait {path}: {error}") from error


def _checked_frames(output: object, frames_per_call: int) -> npt.NDArray[np.uint8]:
    """The frames of a ``generate()`` result, or a raise saying why they cannot play."""
    if not isinstance(output, AvatarOutput):
        raise TypeError(f"generate() must return AvatarOutput, not {type(output).__name__}")
    frames = np.asarray(output.frames)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(
            f"AvatarOutput.frames must be uint8 (N, height, width, 3), not {frames.dtype} "
            f"{frames.shape}"
        )
    if frames.shape[0] > frames_per_call:
        raise ValueError(
            f"generate() returned {frames.shape[0]} frames, more than frames_per_call "
            f"({frames_per_call})"
        )
    return frames


def _resample(
    samples: npt.NDArray[np.int16], source: int, target: int, length: int
) -> npt.NDArray[np.int16]:
    """Resample one call's speech from *source* to *target* Hz, exactly *length* samples long."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=target)
    frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
    frame.sample_rate = source
    chunks = [*resampler.resample(frame), *resampler.resample(None)]
    joined = (
        np.concatenate([c.to_ndarray().reshape(-1) for c in chunks]).astype(np.int16)
        if chunks
        else np.zeros(0, dtype=np.int16)
    )
    out = np.zeros(length, dtype=np.int16)
    out[: min(length, joined.size)] = joined[:length]
    return out


def _metadata(raw: bytes | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        info = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return {}
    return info if isinstance(info, dict) else {}


def _shown_value(value: Any) -> Any:
    """A control's value as ``avatar_state`` shows it: an upload by its name."""
    if isinstance(value, UploadedFile):
        return {"name": value.name, "mime_type": value.mime_type}
    if isinstance(value, list):
        return [_shown_value(v) for v in value]
    return value


def _nothing() -> None:
    """Return at once: a no-op the render thread runs once the call before it is done."""
