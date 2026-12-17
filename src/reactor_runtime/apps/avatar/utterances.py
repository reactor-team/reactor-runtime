"""The replies a talking avatar says: their speech, and how much of each has played.

A reply is one stream on ``agent_audio``: the frames that carry its
``stream_id``, then the empty frame that ends it. :class:`Replies` keeps a
session's replies in the order their first frame arrived, and plays them in
that order: a later reply never overtakes or cuts the one before it, even
when its speech arrives first.

Nothing here reads a clock or the runtime. Times are seconds on whatever clock
the caller passes, so a test drives it by hand.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

_NO_SAMPLES: npt.NDArray[np.int16] = np.zeros(0, dtype=np.int16)


@dataclass(frozen=True)
class Block:
    """A call on the playout clock that carries a reply's speech.

    Attributes:
        start: When its first frame plays.
        seconds: How much of the reply's speech it carries, in seconds.
    """

    start: float
    seconds: float


@dataclass
class Reply:
    """One reply: the speech still to render, and the calls that carry what was rendered.

    Attributes:
        id: The stream id the reply arrived under.
        pending: Samples received and not yet taken for a call.
        rendering: Samples taken for a call that has not landed yet.
        received: Samples received in all.
        ended: Whether the frame that ends the stream has arrived.
        ended_at: When it arrived.
        cleared: Whether an interrupt dropped the reply.
        started_reported: Whether ``playback_started`` was sent for it.
        finished_reported: Whether ``playback_finished`` was sent for it.
        blocks: The calls that carry its speech, in playout order.
    """

    id: str
    pending: int = 0
    rendering: int = 0
    received: int = 0
    ended: bool = False
    ended_at: float | None = None
    cleared: bool = False
    started_reported: bool = False
    finished_reported: bool = False
    blocks: list[Block] = field(default_factory=list)
    _chunks: deque[npt.NDArray[np.int16]] = field(default_factory=deque, repr=False)

    def push(self, samples: npt.NDArray[np.int16]) -> None:
        """Add speech that arrived for the reply."""
        if samples.size:
            self._chunks.append(samples)
            self.pending += samples.size
            self.received += samples.size

    def take(self, n: int) -> npt.NDArray[np.int16]:
        """Take up to *n* samples from the front of the pending speech."""
        out: list[npt.NDArray[np.int16]] = []
        need = n
        while need and self._chunks:
            head = self._chunks.popleft()
            if head.size > need:
                self._chunks.appendleft(head[need:])
                head = head[:need]
            out.append(head)
            need -= head.size
        taken = np.concatenate(out) if out else _NO_SAMPLES
        self.pending -= taken.size
        return taken

    def peek(self, n: int) -> npt.NDArray[np.int16]:
        """Return up to *n* samples from the front of the pending speech, leaving them pending."""
        out: list[npt.NDArray[np.int16]] = []
        need = n
        for chunk in self._chunks:
            if not need:
                break
            part = chunk[:need]
            out.append(part)
            need -= part.size
        return np.concatenate(out) if out else _NO_SAMPLES

    def give_back(self, samples: npt.NDArray[np.int16]) -> None:
        """Put speech a call did not show back at the front of the pending speech."""
        if samples.size:
            self._chunks.appendleft(samples)
            self.pending += samples.size

    def drop(self) -> None:
        """Drop the speech still pending."""
        self._chunks.clear()
        self.pending = 0

    def stop_at(self, now: float) -> None:
        """End the reply's speech at *now*: its blocks after it no longer carry speech."""
        self.blocks = [
            Block(b.start, min(b.seconds, now - b.start)) for b in self.blocks if b.start < now
        ]

    def position(self, now: float) -> float:
        """Seconds of the reply that have played by *now*."""
        return sum(min(max(now - b.start, 0.0), b.seconds) for b in self.blocks)

    def finish_at(self) -> float | None:
        """When the reply's last speech plays, once its end arrived and all of it is scheduled."""
        if not self.ended or self.pending or self.rendering or not self.blocks:
            return None
        return max(b.start + b.seconds for b in self.blocks)


class Replies:
    """A session's replies, in the order their first frame arrived.

    Args:
        keep_s: How long a reply is kept once it was reported or cleared and
            its end arrived, so late frames of it are recognised and dropped.
    """

    def __init__(self, keep_s: float = 30.0) -> None:
        self._keep_s = keep_s
        self._replies: dict[str, Reply] = {}

    def __iter__(self) -> Iterator[Reply]:
        return iter(list(self._replies.values()))

    def __len__(self) -> int:
        return len(self._replies)

    def receive(self, stream_id: str, samples: npt.NDArray[np.int16]) -> Reply:
        """Add a frame of speech for the reply *stream_id*, opening the reply if it is new.

        A frame for a reply an interrupt cleared is dropped.
        """
        reply = self._replies.get(stream_id)
        if reply is None:
            reply = self._replies[stream_id] = Reply(stream_id)
        if not reply.cleared:
            reply.push(samples)
        return reply

    def end(self, stream_id: str, now: float) -> Reply:
        """Mark the reply *stream_id* ended, opening it if its end is the first frame that came."""
        reply = self._replies.get(stream_id)
        if reply is None:
            reply = self._replies[stream_id] = Reply(stream_id)
        reply.ended = True
        reply.ended_at = now
        return reply

    def next_speech(self) -> Reply | None:
        """The reply whose speech the next speech call carries, or ``None`` to wait.

        Replies play strictly in arrival order. A reply still open with
        nothing pending holds back the ones after it, so a later reply waits
        for the earlier one to end instead of cutting into it.
        """
        for reply in self._replies.values():
            if reply.cleared:
                continue
            if reply.pending:
                return reply
            if not reply.ended:
                return None
        return None

    def active(self) -> list[Reply]:
        """The replies not cleared and not yet reported finished that have speech, in order."""
        return [
            r
            for r in self._replies.values()
            if not r.cleared and not r.finished_reported and r.received
        ]

    def forget_stale(self, now: float, keep: Iterable[Reply] = ()) -> None:
        """Forget replies that ended longer than ``keep_s`` ago and need nothing more.

        A reply needs nothing more once it was reported finished or cleared,
        or when its stream ended without any speech. The replies in *keep* are
        kept whatever their state: their frames still play, or their report
        is still due.
        """
        kept = {id(r) for r in keep}
        stale = [
            key
            for key, r in self._replies.items()
            if (r.cleared or r.finished_reported or not r.received)
            and r.ended_at is not None
            and now - r.ended_at > self._keep_s
            and id(r) not in kept
        ]
        for key in stale:
            del self._replies[key]
