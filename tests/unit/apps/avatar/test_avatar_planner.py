"""What a talking avatar renders next, and the playout clock it keeps."""

from __future__ import annotations

import numpy as np
import pytest

from reactor_runtime.apps.avatar.planner import (
    IDLE_MARGIN_S,
    RENDER_WINDOW,
    RENDER_WINDOW_MIN,
    SPEECH_MARGIN_FLOOR_S,
    Pacing,
    Plan,
    Planner,
    Playout,
)
from reactor_runtime.apps.avatar.utterances import Block, Replies

PACING = Pacing(fps=25, chunk_frames=10)


def kind(plan: Plan | None) -> str:
    assert plan is not None
    return plan.kind


def speech(n: int) -> np.ndarray:
    return np.ones(n, dtype=np.int16)


def test_the_pacing_counts_samples_at_24_khz() -> None:
    assert PACING.samples_per_frame == 960
    assert PACING.chunk_samples == 9600
    assert PACING.chunk_seconds == 0.4


def test_the_playout_clock_queues_after_what_plays_and_cuts_at_a_flush() -> None:
    clock = Playout()

    assert clock.schedule(10.0, 0.4) == 10.0
    assert clock.schedule(10.1, 0.4) == 10.4
    assert abs(clock.lead(10.2) - 0.6) < 1e-9

    clock.cut(10.3)
    assert clock.lead(10.3) == 0.0


def test_a_chunk_of_speech_is_rendered_next() -> None:
    planner = Planner(PACING, now=0.0)
    replies = Replies()
    replies.receive("r", speech(PACING.chunk_samples - 1))

    assert kind(planner.next(replies, 0.0)) == "silent"

    replies.receive("r", speech(1))
    plan = planner.next(replies, 0.0)
    assert plan is not None
    assert plan.kind == "speech"
    assert plan.reply is not None


def test_the_end_of_a_reply_is_rendered_even_short_of_a_chunk() -> None:
    planner = Planner(PACING, now=0.0)
    replies = Replies()
    replies.receive("r", speech(100))
    replies.end("r", now=0.0)

    plan = planner.next(replies, 0.0)
    assert plan is not None
    assert plan.kind == "speech"


def speaking(planner: Planner, seconds: float) -> None:
    """Queue *seconds* of a reply's speech on the playout clock from 0."""
    planner.place(0.0, round(seconds * PACING.fps), speech=True, opens_reply=True)


def test_speech_starts_at_a_render_time_and_a_chunk_until_render_times_are_known() -> None:
    planner = Planner(PACING, now=0.0)
    planner.rendered(planner.render_s)
    speaking(planner, 2.0)
    replies = Replies()
    replies.receive("r", speech(PACING.chunk_samples))
    due = 2.0 - (planner.render_s + PACING.chunk_seconds)

    assert planner.next(replies, due - 0.01) is None
    assert kind(planner.next(replies, due + 0.01)) == "speech"


def test_a_slower_model_starts_its_speech_earlier() -> None:
    fast, slow = Planner(PACING, now=0.0), Planner(PACING, now=0.0)
    for _ in range(30):
        fast.rendered(0.1)
        slow.rendered(0.35)
    replies = Replies()
    replies.receive("r", speech(PACING.chunk_samples))
    for planner in (fast, slow):
        speaking(planner, 1.0)

    assert fast.next(replies, 0.6) is None
    assert kind(slow.next(replies, 0.6)) == "speech"


def test_the_speech_margin_is_one_chunk_until_enough_calls_are_timed() -> None:
    planner = Planner(PACING, now=0.0)

    for _ in range(RENDER_WINDOW_MIN - 1):
        planner.rendered(0.1)
        assert planner.speech_margin == PACING.chunk_seconds

    planner.rendered(0.1)
    assert planner.speech_margin < PACING.chunk_seconds


def test_steady_render_times_keep_only_the_floor_queued() -> None:
    planner = Planner(PACING, now=0.0)
    for _ in range(RENDER_WINDOW):
        planner.rendered(0.1)
    planner.render_s = 0.1
    speaking(planner, 2.0)
    replies = Replies()
    replies.receive("r", speech(PACING.chunk_samples))
    due = 2.0 - (0.1 + SPEECH_MARGIN_FLOOR_S)

    assert planner.speech_margin == pytest.approx(SPEECH_MARGIN_FLOOR_S)
    assert planner.next(replies, due - 0.01) is None
    assert kind(planner.next(replies, due + 0.01)) == "speech"


def test_one_slow_call_keeps_its_spread_queued_until_it_leaves_the_window() -> None:
    planner = Planner(PACING, now=0.0)
    for elapsed in [0.1] * (RENDER_WINDOW - 1) + [0.2]:
        planner.rendered(elapsed)
    planner.render_s = 0.1

    assert planner.speech_margin == pytest.approx(SPEECH_MARGIN_FLOOR_S + 0.1)

    for _ in range(RENDER_WINDOW - 1):
        planner.rendered(0.1)
    planner.render_s = 0.1
    assert planner.speech_margin == pytest.approx(SPEECH_MARGIN_FLOOR_S + 0.1)

    planner.rendered(0.1)
    planner.render_s = 0.1
    assert planner.speech_margin == pytest.approx(SPEECH_MARGIN_FLOOR_S)


def test_a_reply_opening_over_silent_frames_renders_at_once() -> None:
    planner = Planner(PACING, now=0.0)
    for _ in range(RENDER_WINDOW):
        planner.rendered(0.1)
    planner.place(0.0, 10, speech=False, opens_reply=False)  # 0.4 s of silent frames
    replies = Replies()
    replies.receive("r", speech(PACING.chunk_samples))

    # The silent frames are dropped when the call lands, so waiting for them
    # to drain would only delay the reply.
    assert kind(planner.next(replies, 0.0)) == "speech"


def test_pipelined_speech_skips_silence_until_its_first_frames_land() -> None:
    planner = Planner(PACING, now=0.0)
    for _ in range(RENDER_WINDOW):
        planner.rendered(0.1)
    planner.place(0.0, 10, speech=False, opens_reply=False)
    replies = Replies()
    reply = replies.receive("r", speech(3 * PACING.chunk_samples))

    # The first call takes speech but returns the previous silent chunk.
    assert kind(planner.next(replies, 0.0)) == "speech"
    reply.rendering += reply.take(PACING.chunk_samples).size
    planner.place(0.1, 10, speech=False, opens_reply=False)
    assert planner.playout.lead(0.1) > planner.render_s + planner.speech_margin

    # The next call returns the first speaking frames, replacing the silence.
    assert kind(planner.next(replies, 0.1)) == "speech"
    reply.rendering += reply.take(PACING.chunk_samples).size
    start, cut = planner.place(0.2, 10, speech=True, opens_reply=True)
    assert cut
    assert start == 0.2
    reply.rendering -= PACING.chunk_samples
    reply.blocks.append(Block(start, PACING.chunk_seconds))
    assert planner.next(replies, 0.2) is None


def test_the_wait_ends_at_the_speech_deadline_when_a_reply_is_ready() -> None:
    planner = Planner(PACING, now=0.0)
    for elapsed in [0.1] * (RENDER_WINDOW - 1) + [0.15]:
        planner.rendered(elapsed)
    planner.render_s = 0.1
    speaking(planner, 2.0)
    replies = Replies()
    replies.receive("r", speech(PACING.chunk_samples))
    now = 2.0 - (0.1 + planner.speech_margin) - 0.03

    # A silent call would be due later: without a ready reply the wait runs longer.
    assert planner.wait(replies, now) == pytest.approx(0.03)
    assert planner.wait(Replies(), now) > 0.03


def test_the_speech_margin_never_exceeds_one_chunk() -> None:
    planner = Planner(PACING, now=0.0)
    for elapsed in [0.05] * (RENDER_WINDOW - 2) + [1.0, 1.0]:
        planner.rendered(elapsed)
    planner.render_s = 0.05

    assert planner.speech_margin == PACING.chunk_seconds


def test_a_silent_call_waits_until_the_queued_video_runs_low() -> None:
    planner = Planner(PACING, now=0.0)
    planner.playout.schedule(0.0, 1.0)

    assert planner.next(Replies(), 0.0) is None
    due = 1.0 - planner.render_s - IDLE_MARGIN_S
    assert planner.next(Replies(), due + 0.01) is not None
    assert 0 < planner.wait(Replies(), 0.0) <= 0.1


def test_the_avatar_listens_only_while_the_user_talks() -> None:
    planner = Planner(PACING, now=0.0)

    assert kind(planner.next(Replies(), 0.0)) == "silent"
    assert kind(planner.next(Replies(), 60.0)) == "silent"

    planner.user_speaking = True
    assert kind(planner.next(Replies(), 60.0)) == "listening"


def test_a_reply_waiting_for_speech_renders_silence_not_listening() -> None:
    planner = Planner(PACING, now=0.0)
    planner.user_speaking = True
    replies = Replies()
    replies.receive("r", speech(10))

    assert kind(planner.next(replies, 5.0)) == "silent"


def test_a_reply_that_opens_over_silent_frames_drops_them() -> None:
    planner = Planner(PACING, now=0.0)
    planner.place(0.0, 10, speech=False, opens_reply=False)

    start, cut = planner.place(0.1, 10, speech=True, opens_reply=True)

    assert cut
    assert start == 0.1
    assert planner.speech_until == 0.5


def test_an_interrupt_cuts_the_clock() -> None:
    planner = Planner(PACING, now=0.0)
    planner.place(0.0, 10, speech=True, opens_reply=True)

    planner.interrupted(0.2)

    assert planner.playout.lead(0.2) == 0.0
    assert kind(planner.next(Replies(), 0.2)) == "silent"


def test_video_kept_at_an_interrupt_stays_queued_and_the_next_reply_queues_behind_it() -> None:
    planner = Planner(PACING, now=0.0)
    planner.place(0.0, 10, speech=True, opens_reply=True)

    planner.interrupted(0.2, keep_video=True)

    assert planner.playout.lead(0.2) == pytest.approx(0.2)
    start, cut = planner.place(0.25, 10, speech=True, opens_reply=True)
    assert not cut
    assert start == pytest.approx(0.4)
