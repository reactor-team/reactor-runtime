"""What a talking avatar renders next, and when what it rendered plays.

:class:`Playout` is the class's own playout clock: when the last frame it
emitted finishes playing, counted from the frames it handed over at the
playout rate. The playback reports and ``avatar_state`` are timed on it.

:class:`Planner` decides what the next ``generate()`` call renders. A reply's
speech goes first, once a chunk of it is in or its end has arrived. While
only silent frames are queued, ready speech calls run immediately until the
reply's first frames arrive and replace them. Each later speech call starts
when the queued video drops to one render time plus a margin, so it lands
before playback runs out with the margin to spare. The margin covers a call
that renders slower than usual, so it follows the recent render times:
:data:`SPEECH_MARGIN_FLOOR_S` plus how much slower than the smoothed render
time the slowest of the last :data:`RENDER_WINDOW` calls took, never more
than one chunk, and one chunk until :data:`RENDER_WINDOW_MIN` calls have
been timed. Otherwise the planner waits until the queued video runs low, then
plans a silent call, or a listening one while the user talks.

Nothing here reads a clock or the runtime. Times are seconds on whatever clock
the caller passes, so a test drives it by hand.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from reactor_runtime.apps.avatar.contract import SPEECH_RATE, CallKind
from reactor_runtime.apps.avatar.utterances import Replies, Reply

IDLE_MARGIN_S = 0.1
"""Video still queued, in seconds, when a silent call is planned to land."""

SPEECH_MARGIN_FLOOR_S = 0.1
"""The least video, in seconds, beyond one render time queued when a reply's next call starts."""

RENDER_WINDOW = 16
"""How many recent render times the speech margin is measured over."""

RENDER_WINDOW_MIN = 8
"""How many calls must be timed before the speech margin drops below one chunk."""

MIN_WAIT_S = 0.005
"""The shortest the loop waits before asking the planner again, in seconds."""

MAX_WAIT_S = 0.1
"""The longest the loop waits before asking the planner again when nothing wakes it, in seconds."""


class Playout:
    """The playout clock: when the last frame handed over finishes playing."""

    def __init__(self) -> None:
        self.end = 0.0

    def lead(self, now: float) -> float:
        """Seconds of video queued ahead of *now*."""
        return max(self.end - now, 0.0)

    def schedule(self, now: float, seconds: float) -> float:
        """Put *seconds* of video after what is queued, and return when it starts."""
        start = max(now, self.end)
        self.end = start + seconds
        return start

    def cut(self, now: float) -> None:
        """Drop what is queued after *now*, as a flush does."""
        self.end = now


@dataclass(frozen=True)
class Pacing:
    """The class settings the planner paces calls by.

    Attributes:
        fps: The playout rate, in frames per second.
        chunk_frames: The frames of one chunk, what one ``generate()`` call
            renders at most.
    """

    fps: int
    chunk_frames: int

    @property
    def chunk_seconds(self) -> float:
        """Seconds of video one full chunk plays for."""
        return self.chunk_frames / self.fps

    @property
    def samples_per_frame(self) -> int:
        """Samples of 24 kHz speech one frame plays with."""
        return SPEECH_RATE // self.fps

    @property
    def chunk_samples(self) -> int:
        """Samples of 24 kHz speech one full chunk carries."""
        return self.chunk_frames * self.samples_per_frame


@dataclass(frozen=True)
class Plan:
    """What the next call renders.

    Attributes:
        kind: ``"speech"``, ``"silent"`` or ``"listening"``.
        reply: The reply a speech call carries; ``None`` otherwise.
    """

    kind: CallKind
    reply: Reply | None = None


class Planner:
    """Decide what each call renders, and keep the playout clock.

    Args:
        pacing: The class settings.
        now: When the session started.
    """

    def __init__(self, pacing: Pacing, now: float) -> None:
        self.pacing = pacing
        self.playout = Playout()
        self.user_speaking = False
        # Seconds a call takes to render, smoothed: paces every call.
        self.render_s = pacing.chunk_seconds / 2
        # The most recent render times, which the speech margin is measured over.
        self.recent: deque[float] = deque(maxlen=RENDER_WINDOW)
        # When the last frames a new reply must not cut end on the playout clock:
        # a reply's speech, or the frames of a cut reply that play out.
        self.kept_until = now

    @property
    def speech_margin(self) -> float:
        """Seconds of video, beyond one render time, still queued when a reply's next call starts.

        How much slower than the smoothed render time the slowest of the last
        :data:`RENDER_WINDOW` calls took, plus :data:`SPEECH_MARGIN_FLOOR_S`:
        one slow call keeps the margin up until it leaves the window. Never
        above one chunk, and one chunk until :data:`RENDER_WINDOW_MIN` calls
        have been timed.
        """
        chunk = self.pacing.chunk_seconds
        if len(self.recent) < RENDER_WINDOW_MIN:
            return chunk
        spread = max(max(self.recent) - self.render_s, 0.0)
        return min(SPEECH_MARGIN_FLOOR_S + spread, chunk)

    def next(self, replies: Replies, now: float) -> Plan | None:
        """Return what the next call renders, or ``None`` to wait."""
        lead = self.playout.lead(now)
        reply = replies.next_speech()
        if reply is not None and self._ready(reply):
            if (
                not self._opens_over_silence(reply, now)
                and lead > self.render_s + self.speech_margin
            ):
                return None
            return Plan("speech", reply)
        if lead > self.render_s + IDLE_MARGIN_S:
            return None
        if reply is None and self.user_speaking:
            return Plan("listening")
        return Plan("silent")

    def wait(self, replies: Replies, now: float) -> float:
        """How long until the next call is due, bounded: a reply's speech call, or a silent one."""
        reply = replies.next_speech()
        margin = self.speech_margin if reply is not None and self._ready(reply) else IDLE_MARGIN_S
        due = self.playout.lead(now) - (self.render_s + margin)
        return min(max(due, MIN_WAIT_S), MAX_WAIT_S)

    def _ready(self, reply: Reply) -> bool:
        """Whether *reply* has a call's worth of speech in, or its end has arrived."""
        return reply.pending >= self.pacing.chunk_samples or reply.ended

    def _opens_over_silence(self, reply: Reply, now: float) -> bool:
        """Whether the first frames of *reply* can replace queued silence."""
        # A pipelined model can need another call to return the speech it took.
        return not reply.blocks and self.kept_until <= now

    def rendered(self, elapsed: float) -> None:
        """Count a call that took *elapsed* seconds to render."""
        self.render_s = 0.8 * self.render_s + 0.2 * elapsed
        self.recent.append(elapsed)

    def place(self, now: float, frames: int, kept: bool, opens_reply: bool) -> tuple[float, bool]:
        """Put a rendered call of *frames* frames on the playout clock.

        A call that opens a reply, landing while only silent frames are
        queued, drops them so the speech plays now rather than after them.
        Frames placed *kept* are never dropped that way: a reply's speech, and
        the frames of a reply an interrupt cut that play out.

        Returns:
            When the call's first frame plays, and whether queued frames were
            dropped for it, which the caller flushes.
        """
        cut = opens_reply and self.kept_until <= now < self.playout.end
        if cut:
            self.playout.cut(now)
        start = self.playout.schedule(now, frames / self.pacing.fps)
        if kept:
            self.kept_until = self.playout.end
        return start, cut

    def interrupted(self, now: float, *, keep_video: bool = False) -> None:
        """Cut the playout clock at an interrupt, unless the video plays on.

        With *keep_video* the queued frames play out silent, and the next
        reply queues behind them rather than cutting them: a model whose
        frames continue from the last one it rendered would otherwise jump.
        """
        if keep_video:
            self.kept_until = self.playout.end
        else:
            self.playout.cut(now)
            self.kept_until = now
