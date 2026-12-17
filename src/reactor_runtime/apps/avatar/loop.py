"""The session loop behind :class:`~reactor_runtime.apps.avatar.app.ReactorAvatarApp`.

:class:`_AvatarLoop` holds one session's timing-sensitive state and runs it:
the replies arriving on ``agent_audio``, what each call renders on the render
thread, pairing frames with their speech, the playout clock, interrupts, the
playback reports, and stepped clips. The public class owns the model author's
surface and hands the session to this loop.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import functools
import inspect
import json
import os
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import av
import numpy as np
import numpy.typing as npt

from reactor_runtime.apps.avatar.contract import (
    MAX_DELAY_CALLS,
    SPEECH_RATE,
    AvatarControls,
    AvatarFailed,
    AvatarInput,
    AvatarInterrupt,
    AvatarMedia,
    AvatarOutput,
    AvatarState,
    CallKind,
    PlaybackFinished,
    PlaybackStarted,
)
from reactor_runtime.apps.avatar.planner import Pacing, Plan, Planner
from reactor_runtime.apps.avatar.portrait import PortraitError, load_portrait
from reactor_runtime.apps.avatar.utterances import Block, Replies, Reply
from reactor_runtime.core.model import (
    SessionStarted,
    UploadedFile,
)
from reactor_runtime.core.values import InputFrame
from reactor_runtime.interface.app.step_completed import StepCompleted
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.input_buffer import InputBuffer, ReadMode
from reactor_runtime.interface.internal.reactor_core import STEP_SESSION
from reactor_runtime.log import get_logger
from reactor_runtime.model_server.client import ModelClient
from reactor_runtime.model_server.config import SOCKET_ENV
from reactor_runtime.model_server.errors import ModelServerLost, StepUnanswered

if TYPE_CHECKING:
    from reactor_runtime.apps.avatar.app import ReactorAvatarApp

logger = get_logger(__name__)

PUMP_INTERVAL_S = 0.01
"""How often arriving speech is moved out of ``agent_audio`` into its replies, in seconds."""

REPORT_INTERVAL_S = 0.02
"""How often the playback reports and ``avatar_state`` are checked against the clock, in seconds."""

_VIDEO_TRACK = "main_video"
_AUDIO_TRACK = "main_audio"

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
    # How long generate() took for this call, once it returned.
    elapsed: float = 0.0


@dataclass
class _Clipped:
    """A stepped clip's call whose frames come back with a later call."""

    input: AvatarInput
    speech: npt.NDArray[np.int16]
    speech_samples: int
    # Whether the call carries the clip's speech; the silent calls added after
    # a clip are rendered only to bring its last frames back.
    shown: bool


@dataclass
class _Session:
    """Everything one session keeps."""

    stepped: bool
    planner: Planner
    portrait: npt.NDArray[np.uint8] | None
    # The runtime's count of the session, which its media and step reports carry.
    number: int
    replies: Replies = field(default_factory=Replies)
    portrait_sent: bool = False
    portrait_description: str | None = None
    calls: int = 0
    failed: bool = False
    rendering: _Call | None = None
    preroll: tuple[_Call, asyncio.Future[tuple[AvatarOutput, float]]] | None = None
    # Calls handed to the model whose frames come back with a later call, earliest first.
    waiting: deque[_Call] = field(default_factory=deque)
    clip_waiting: deque[_Clipped] = field(default_factory=deque)
    shown: deque[_Shown] = field(default_factory=deque)
    on_screen: tuple[str, dict[str, Any]] | None = None
    warned_unstreamed: bool = False
    # Replies an interrupt cut whose rendered frames still play, because the
    # model's on_interrupt() kept the picture; and of those, the ones whose
    # sound it flushed, which play silent.
    tails: list[Reply] = field(default_factory=list)
    silent_tails: list[Reply] = field(default_factory=list)
    # The playback_finished reports of the replies interrupts cut, in reply
    # order. A position of None is a reply whose frames play out with their
    # speech: it is reported, with the speech they showed, once they have
    # played, and the reports after it wait with it.
    held_reports: list[tuple[Reply, float | None]] = field(default_factory=list)


class _AvatarLoop:
    """The avatar's loop state and logic, kept off the app so a model's names stay its own."""

    def __init__(self, app: ReactorAvatarApp) -> None:
        cls = type(app)
        self.app = app
        self.pacing = Pacing(
            fps=round(cls.fps),
            chunk_frames=cast(int, cls.chunk_frames),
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
        return (
            len(s.replies)
            + (s.rendering is not None)
            + (s.preroll is not None)
            + len(s.waiting)
            + len(s.clip_waiting)
            + len(s.tails)
            + len(s.held_reports)
        )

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
            number=self.app._sessions_started,
        )
        # The state a session starts in is not a change, so it is not sent; a
        # client that wants it asks with get_state.
        s.on_screen = ("silent", self._controls())
        self.session = s
        if self.client is not None:
            reset = functools.partial(self.client.reset, session_id=event.session_id)
            try:
                await asyncio.get_running_loop().run_in_executor(self.render_pool, reset)
            except _LOST_MODEL as error:
                self.app.crash(error)
                return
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

    def set_portrait(self, portrait: npt.NDArray[np.uint8], description: str | None = None) -> None:
        s = self.session
        if s is not None:
            s.portrait = portrait
            s.portrait_description = description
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
                # The session's first call binds the portrait, so its render
                # time is not representative of steady-state pacing.
                timed = s.preroll is None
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
                    if timed and s is self.session:
                        # The render time of the call that just returned: with a
                        # pipelined model its frames show an earlier call.
                        s.planner.rendered(call.elapsed)
                    shown = await self._match(call, *output)
                    if shown is not None:
                        await self._land(*shown)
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
            await self._sleep(s.planner.wait(s.replies, now))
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
        chunk_samples = self.pacing.chunk_samples
        speech = np.zeros(chunk_samples, dtype=np.int16)
        taken = 0
        if plan.reply is not None:
            reply_speech = plan.reply.take(chunk_samples)
            taken = reply_speech.size
            speech[:taken] = reply_speech
            plan.reply.rendering += taken
        next_speech = None
        if self.app.lookahead:
            upcoming = s.replies.next_speech()
            peeked = upcoming.peek(chunk_samples) if upcoming is not None else speech[:0]
            next_speech = np.zeros(chunk_samples, dtype=np.int16)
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
            portrait_description=s.portrait_description if portrait is not None else None,
        )

    def _at_model_rate(self, speech: npt.NDArray[np.int16]) -> npt.NDArray[np.int16]:
        rate = self.app.sample_rate
        if rate == SPEECH_RATE:
            return speech
        return _resample(speech, SPEECH_RATE, rate, speech.size * rate // SPEECH_RATE)

    def _start_render(self, call: _Call) -> asyncio.Future[tuple[AvatarOutput, float]]:
        call.session.rendering = call

        def render() -> tuple[AvatarOutput, float]:
            started = time.perf_counter()
            output = self.app.generate(call.input)
            return output, time.perf_counter() - started

        loop = asyncio.get_running_loop()
        return loop.run_in_executor(self.render_pool, render)

    async def _finish_render(
        self, call: _Call, future: asyncio.Future[tuple[AvatarOutput, float]]
    ) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.int16] | None] | None:
        """Wait for a call to render; its frames and audio, or ``None`` when the model failed."""
        s = call.session
        try:
            output, elapsed = await future
            checked = _checked_output(output, self.pacing.chunk_frames)
        except _LOST_MODEL:
            raise
        except Exception as error:
            await self._fail(s, f"{type(error).__name__}: {error}", error)
            return None
        finally:
            if s.rendering is call:
                s.rendering = None
        call.elapsed = elapsed
        return checked

    async def _match(
        self, call: _Call, frames: npt.NDArray[np.uint8], audio: npt.NDArray[np.int16] | None
    ) -> tuple[_Call, npt.NDArray[np.uint8]] | None:
        """The call whose speech the frames show, with them; ``None`` when none is shown yet."""
        s = call.session
        if audio is None:
            # A call an interrupt stopped early may return nothing, as on_interrupt
            # allows; _land drops it, and the calls still due keep waiting.
            stopped = not frames.shape[0] and call.reply is not None and call.epoch != self.epoch
            if s.waiting and not stopped:
                await self._fail(s, "generate() returned no audio while earlier frames are due")
                return None
            return call, frames
        s.waiting.append(call)
        if not audio.size:
            if frames.shape[0]:
                await self._fail(s, "generate() returned frames with an empty audio")
            return None
        earliest = s.waiting.popleft()
        reason = _mismatch(audio, frames, earliest.input, earliest.speech_samples, self.pacing)
        if reason is not None:
            await self._fail(s, reason)
            return None
        return earliest, frames

    async def _land(self, call: _Call, frames: npt.NDArray[np.uint8]) -> None:
        """Pair a call's frames with their speech, put it on the clock, emit and report it."""
        s = call.session
        reply = call.reply
        if reply is not None:
            reply.rendering -= call.speech_samples
        # A call of a reply an interrupt cut lands only when the model kept its picture.
        tail = reply is not None and _holds(s.tails, reply)
        if s is not self.session or (reply is not None and call.epoch != self.epoch and not tail):
            return
        n = int(frames.shape[0])
        if not n:
            if tail and call.epoch != self.epoch:
                # A cut call whose frames the model kept, stopped early after all.
                return
            # An empty result is for a call the model stopped after an interrupt,
            # which the epoch check above drops; any other would be planned again.
            await self._fail(s, "generate() returned no frames")
            return
        used = min(n * self.pacing.samples_per_frame, self.pacing.chunk_samples)
        speech_used = min(call.speech_samples, used)
        if reply is not None and call.speech_samples > used and not reply.cleared:
            # The call showed less than the speech it took: the rest leads the next call.
            reply.give_back(call.speech[used : call.speech_samples])
        audio = call.speech[:used]
        if tail and _holds(s.silent_tails, reply):
            audio = np.zeros_like(audio)
            speech_used = 0
        now = self.clock()
        opens_reply = reply is not None and not reply.blocks and not tail
        # A cut reply's frames that play out, silent or not, are kept from the next reply.
        kept = speech_used > 0 or tail
        start, cut = s.planner.place(now, n, kept=kept, opens_reply=opens_reply)
        if cut:
            # Only silent frames were queued ahead of the reply: drop them so it plays now.
            self.app.output.flush(hold=True)
        if reply is not None and speech_used:
            reply.blocks.append(Block(start, speech_used / SPEECH_RATE))
        s.shown.append(_Shown(start, call.input.kind, call.controls))
        out = AvatarMedia(main_video=frames, main_audio=audio.reshape(1, -1))
        # The call's media and report belong to the session it began in, even
        # if that session ends while the emit waits for room downstream.
        token = STEP_SESSION.set(s.number)
        try:
            await self.app.emit(out)
        finally:
            STEP_SESSION.reset(token)
        report, files = await self.app._take_returned_files(
            StepCompleted(output=out, elapsed=call.elapsed)
        )
        self.app._report_step(report, s.number, files=files)

    def _release_reports(self, s: _Session, now: float) -> list[ModelMessage]:
        """The held reports the clock has reached, in reply order.

        A reply whose frames play out with their speech is reported once all
        of them have landed and played, after its ``playback_started``, with
        the speech they showed.
        """
        released: list[ModelMessage] = []
        while s.held_reports:
            reply, position = s.held_reports[0]
            if position is None:
                end = max((b.start + b.seconds for b in reply.blocks), default=now)
                if reply.rendering or now < end or not reply.started_reported:
                    break
                position = sum(b.seconds for b in reply.blocks)
            s.held_reports.pop(0)
            released.append(
                PlaybackFinished(playback_position=round(position, 3), interrupted=True)
            )
        _forget_landed(s)
        return released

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
        s.replies.forget_stale(now, keep=[*s.tails, *(reply for reply, _ in s.held_reports)])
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
        """Cut the reply playing, drop the speech not yet played, and report every reply cut.

        The reports the clock already passed go first. Then each reply that
        was received and not yet reported gets one ``playback_finished`` with
        ``interrupted`` set, in the order the replies arrived: the one playing
        at its position, a queued one at 0. Every reply is marked cleared and
        its unrendered speech dropped before the first await, so a second
        interrupt or the report loop landing meanwhile sends nothing more for
        it.

        What happens to the frames already rendered of the replies that have
        frames in playout is the model's: :meth:`ReactorAvatarApp.on_interrupt`
        runs, and the class follows what it flushed. A flush of the picture
        drops them, and the frame on screen holds. A flush of the sound alone
        plays them out silent. No flush plays them out with their speech; those
        replies then report the speech the frames showed once they have
        played, and the reports after them wait with them. A later interrupt
        applies its flush to them too: frames still playing out with their
        speech are what it cuts.
        """
        s = self.session
        if s is None or s.stepped:
            return
        now = self.clock()
        self._drain(s, now)
        natural = self._due(s, now)
        active = s.replies.active()
        speaking = [r for r in s.tails if not _holds(s.silent_tails, r)]
        if not active and not speaking:
            await self._send_all(natural)
            return
        rendering = s.rendering
        cuts = rendering is not None and (
            _holds(active, rendering.reply) or _holds(speaking, rendering.reply)
        )
        call = rendering.input.call if rendering is not None and cuts else None
        for reply in s.replies:
            if not reply.finished_reported:
                reply.cleared = True
                reply.drop()
        for reply in active:
            reply.finished_reported = True
        self.epoch += 1
        video, audio = self._model_interrupt(AvatarInterrupt(call=call))
        # The replies with frames in playout keep them when the model kept the picture.
        kept = [] if video else [r for r in active if r.blocks]
        if video or audio:
            # Their speech stops now, earlier interrupts' tails included.
            for reply in [*active, *s.tails]:
                reply.stop_at(now)
            s.held_reports = [
                (reply, reply.position(now) if position is None else position)
                for reply, position in s.held_reports
            ]
        if video:
            if not audio:
                # A face's speech cannot outlive its picture.
                self.app.output.flush(tracks=[_AUDIO_TRACK])
            s.tails, s.silent_tails = [], []
            s.planner.interrupted(now)
            while s.shown and s.shown[-1].start > now:
                s.shown.pop()
        elif audio:
            s.silent_tails.extend(r for r in [*kept, *speaking] if not _holds(s.silent_tails, r))
            s.planner.interrupted(now, keep_video=True)
        s.tails.extend(kept)
        s.held_reports.extend(
            (reply, None if not audio and _holds(kept, reply) else reply.position(now))
            for reply in active
        )
        self._wake()
        await self._send_all([*natural, *self._release_reports(s, now)])

    def _model_interrupt(self, interrupt: AvatarInterrupt) -> tuple[bool, bool]:
        """Run the model's ``on_interrupt()``; whether it flushed the picture, and the sound.

        A hook that raises is logged, and the output is flushed as the default does.
        """
        output = self.app.output
        with output._recording_flushes() as record:
            try:
                self.app.on_interrupt(interrupt)
            except Exception:
                logger.exception("on_interrupt() raised; flushing the output")
                output.flush(hold=True)
        flushed: set[str] = set()
        for tracks in record:
            if tracks is None:
                return True, True
            flushed |= tracks
        return _VIDEO_TRACK in flushed, _AUDIO_TRACK in flushed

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
        # The held reports go first: a cut reply ends before the next one starts.
        due: list[ModelMessage] = self._release_reports(s, now)
        # Cut replies whose frames play out with their speech start playing
        # like any other; their end is a held report.
        speaking = [r for r in s.tails if not _holds(s.silent_tails, r)]
        for reply in s.replies:
            if not reply.blocks:
                continue
            tail = _holds(speaking, reply)
            if (reply.cleared or reply.finished_reported) and not tail:
                continue
            if not reply.started_reported and now >= reply.blocks[0].start:
                reply.started_reported = True
                due.append(PlaybackStarted())
            if tail:
                continue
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
        speaking = any(b.start <= now < b.start + b.seconds for r in s.replies for b in r.blocks)
        if current is None:
            # Speech an interrupt cut stops mid-call: the call on screen goes on, silent.
            if s.on_screen is not None and s.on_screen[0] == "speaking" and not speaking:
                return "silent", s.on_screen[1]
            return s.on_screen
        s.shown.appendleft(current)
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
        if s.failed:
            return "the avatar failed earlier in this session and renders nothing more"
        if not clip.size:
            return "agent_audio holds no speech: send the clip in the request's media_input"
        if s.portrait is None:
            return (
                "no portrait: set one with set_avatar in the starting input, or declare "
                "default_portrait"
            )
        return None

    async def render_clip(self, clip: npt.NDArray[np.int16]) -> StepCompleted:
        """Render a step request's speech call after call, as one result.

        A model that returns its frames later, with ``audio``, gets silent
        calls after the clip until every frame of the clip is back.
        """
        s = self.session
        assert s is not None
        loop = asyncio.get_running_loop()
        chunk_samples = self.pacing.chunk_samples
        spf = self.pacing.samples_per_frame
        frames: list[npt.NDArray[np.uint8]] = []
        audio: list[npt.NDArray[np.int16]] = []
        elapsed = 0.0
        pending = clip
        due = 0
        added = 0
        while pending.size or due:
            if not pending.size:
                if added == MAX_DELAY_CALLS:
                    return StepCompleted(
                        error=f"the clip's last frames did not come back within {added} calls",
                        elapsed=elapsed,
                    )
                added += 1
            speech_samples = min(chunk_samples, pending.size)
            speech = np.zeros(chunk_samples, dtype=np.int16)
            speech[:speech_samples] = pending[:speech_samples]
            next_speech = None
            if self.app.lookahead:
                ahead = pending[chunk_samples : 2 * chunk_samples]
                next_speech = np.zeros(chunk_samples, dtype=np.int16)
                next_speech[: ahead.size] = ahead
            input = self._input(s, speech, next_speech, "speech" if speech_samples else "silent")
            started = time.perf_counter()
            try:
                output = await loop.run_in_executor(self.render_pool, self.app.generate, input)
                rendered, returned = _checked_output(output, self.pacing.chunk_frames)
            except _LOST_MODEL:
                raise
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"
                await self._fail(s, reason, error)
                return StepCompleted(error=reason, elapsed=elapsed)
            elapsed += time.perf_counter() - started
            if returned is None:
                if s.clip_waiting:
                    reason = "generate() returned no audio while earlier frames are due"
                    return StepCompleted(error=reason, elapsed=elapsed)
                shown = _Clipped(input, speech, speech_samples, shown=True)
            else:
                s.clip_waiting.append(_Clipped(input, speech, speech_samples, bool(speech_samples)))
                due += bool(speech_samples)
                pending = pending[speech_samples:]
                if not returned.size:
                    if rendered.shape[0]:
                        reason = "generate() returned frames with an empty audio"
                        return StepCompleted(error=reason, elapsed=elapsed)
                    continue
                shown = s.clip_waiting.popleft()
                reason = _mismatch(
                    returned, rendered, shown.input, shown.speech_samples, self.pacing
                )
                if reason is not None:
                    return StepCompleted(error=reason, elapsed=elapsed)
                if not shown.shown:
                    continue
                due -= 1
            if not rendered.shape[0]:
                return StepCompleted(error="generate() returned no frames", elapsed=elapsed)
            # The call the clip ends in keeps only the frames its speech fills.
            n = min(int(rendered.shape[0]), -(-shown.speech_samples // spf))
            used = min(n * spf, chunk_samples)
            frames.append(rendered[:n])
            audio.append(shown.speech[:used])
            if returned is None:
                pending = pending[min(shown.speech_samples, used) :]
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


def _checked_output(
    output: object, chunk_frames: int
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.int16] | None]:
    """The frames and audio of a ``generate()`` result, or a raise saying why they cannot play."""
    if not isinstance(output, AvatarOutput):
        raise TypeError(f"generate() must return AvatarOutput, not {type(output).__name__}")
    frames = np.asarray(output.frames)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(
            f"AvatarOutput.frames must be uint8 (N, height, width, 3), not {frames.dtype} "
            f"{frames.shape}"
        )
    if frames.shape[0] > chunk_frames:
        raise ValueError(
            f"generate() returned {frames.shape[0]} frames, more than chunk_frames ({chunk_frames})"
        )
    if output.audio is None:
        return frames, None
    audio = np.asarray(output.audio)
    if audio.dtype != np.int16 or audio.ndim != 1:
        raise ValueError(
            f"AvatarOutput.audio must be int16 (samples,), not {audio.dtype} {audio.shape}"
        )
    return frames, audio


def _mismatch(
    audio: npt.NDArray[np.int16],
    frames: npt.NDArray[np.uint8],
    earliest: AvatarInput,
    speech_samples: int,
    pacing: Pacing,
) -> str | None:
    """Why returned frames and audio cannot show the earliest call still due, or ``None``."""
    if not np.array_equal(audio, earliest.audio):
        return (
            f"generate() returned audio that is not the audio of call {earliest.call}, the "
            "earliest whose frames are due"
        )
    if int(frames.shape[0]) * pacing.samples_per_frame < speech_samples:
        return (
            f"generate() returned {frames.shape[0]} frames for call {earliest.call}, fewer than "
            "its speech fills"
        )
    return None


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


def _holds(replies: list[Reply], reply: Reply | None) -> bool:
    """Whether *reply* is one of *replies*, by identity."""
    return any(r is reply for r in replies)


def _forget_landed(s: _Session) -> None:
    """Forget the cut replies whose rendered frames have all landed and whose reports went out."""
    held = [reply for reply, _ in s.held_reports]
    s.tails = [r for r in s.tails if r.rendering or _holds(held, r)]
    s.silent_tails = [r for r in s.silent_tails if _holds(s.tails, r)]
