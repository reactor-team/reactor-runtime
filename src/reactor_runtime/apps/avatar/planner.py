"""What a talking avatar renders next, and when what it rendered plays.

:class:`Playout` is the class's own playout clock: when the last frame it
emitted finishes playing, counted from the frames it handed over at the
playout rate. The playback reports and ``avatar_state`` are timed on it.

:class:`Planner` decides what the next ``generate()`` call renders. A reply's
speech goes first, once a call's worth of it is in or its end has arrived, as
long as playout is less than ``speech_lead_s`` ahead. Otherwise the planner
waits until the queued video runs low, then plans a silent call, or a
listening one while the user talks or once the avatar has been quiet for
``listen_after_s``.

Nothing here reads a clock or the runtime. Times are seconds on whatever clock
the caller passes, so a test drives it by hand.
"""

from __future__ import annotations

from dataclasses import dataclass

from reactor_runtime.apps.avatar.contract import SPEECH_RATE, CallKind
from reactor_runtime.apps.avatar.utterances import Replies, Reply

IDLE_MARGIN_S = 0.1
"""Video still queued, in seconds, when a silent call is planned to land."""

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
        frames_per_call: Frames each ``generate()`` call returns at most.
        speech_lead_s: Start another speech call only while the video queued
            ahead of playout, silent and listening frames included, is at or
            below this many seconds; the call can add up to one call's
            duration beyond it.
        listen_after_s: Seconds of silence after speech before the avatar listens.
    """

    fps: int
    frames_per_call: int
    speech_lead_s: float
    listen_after_s: float

    @property
    def call_seconds(self) -> float:
        """Seconds of video one full call renders."""
        return self.frames_per_call / self.fps

    @property
    def samples_per_frame(self) -> int:
        """Samples of 24 kHz speech one frame plays with."""
        return SPEECH_RATE // self.fps

    @property
    def call_samples(self) -> int:
        """Samples of 24 kHz speech one full call carries."""
        return self.frames_per_call * self.samples_per_frame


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
        now: When the session started; the avatar has been quiet since.
    """

    def __init__(self, pacing: Pacing, now: float) -> None:
        self.pacing = pacing
        self.playout = Playout()
        self.user_speaking = False
        # Seconds a call takes to render, smoothed: paces the silent calls.
        self.render_s = pacing.call_seconds / 2
        # When the last call that carries speech ends on the playout clock.
        self.speech_until = now

    def next(self, replies: Replies, now: float) -> Plan | None:
        """Return what the next call renders, or ``None`` to wait."""
        lead = self.playout.lead(now)
        reply = replies.next_speech()
        if reply is not None and (reply.pending >= self.pacing.call_samples or reply.ended):
            if lead > self.pacing.speech_lead_s:
                return None
            return Plan("speech", reply)
        if lead > self.render_s + IDLE_MARGIN_S:
            return None
        quiet_for = now - self.speech_until
        if reply is None and (self.user_speaking or quiet_for >= self.pacing.listen_after_s):
            return Plan("listening")
        return Plan("silent")

    def wait(self, now: float) -> float:
        """How long until the queued video runs low enough for a silent call, bounded."""
        due = self.playout.lead(now) - (self.render_s + IDLE_MARGIN_S)
        return min(max(due, MIN_WAIT_S), MAX_WAIT_S)

    def rendered(self, elapsed: float) -> None:
        """Count a call that took *elapsed* seconds to render."""
        self.render_s = 0.8 * self.render_s + 0.2 * elapsed

    def place(self, now: float, frames: int, speech: bool, opens_reply: bool) -> tuple[float, bool]:
        """Put a rendered call of *frames* frames on the playout clock.

        A call that opens a reply, landing while only silent frames are
        queued, drops them so the speech plays now rather than after them.

        Returns:
            When the call's first frame plays, and whether queued frames were
            dropped for it, which the caller flushes.
        """
        cut = opens_reply and self.speech_until <= now < self.playout.end
        if cut:
            self.playout.cut(now)
        start = self.playout.schedule(now, frames / self.pacing.fps)
        if speech:
            self.speech_until = self.playout.end
        return start, cut

    def interrupted(self, now: float) -> None:
        """Cut the playout clock at an interrupt; the avatar listens from the next call."""
        self.playout.cut(now)
        self.speech_until = now - self.pacing.listen_after_s
