"""What a talking avatar renders next, and the playout clock it keeps."""

from __future__ import annotations

import numpy as np

from reactor_runtime.apps.avatar.planner import IDLE_MARGIN_S, Pacing, Plan, Planner, Playout
from reactor_runtime.apps.avatar.utterances import Replies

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


def test_speech_starts_once_the_queued_video_drops_to_a_render_time_and_a_chunk() -> None:
    planner = Planner(PACING, now=0.0)
    planner.rendered(planner.render_s)
    planner.playout.schedule(0.0, 2.0)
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
        planner.playout.schedule(0.0, 1.0)

    assert fast.next(replies, 0.4) is None
    assert kind(slow.next(replies, 0.4)) == "speech"


def test_a_silent_call_waits_until_the_queued_video_runs_low() -> None:
    planner = Planner(PACING, now=0.0)
    planner.playout.schedule(0.0, 1.0)

    assert planner.next(Replies(), 0.0) is None
    due = 1.0 - planner.render_s - IDLE_MARGIN_S
    assert planner.next(Replies(), due + 0.01) is not None
    assert 0 < planner.wait(0.0) <= 0.1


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


def test_speech_starts_once_the_queued_video_drops_to_a_render_time_and_the_set_minimum() -> None:
    pacing = Pacing(fps=25, chunk_frames=10, min_queued_video_s=0.1)
    planner = Planner(pacing, now=0.0)
    planner.playout.schedule(0.0, 2.0)
    replies = Replies()
    replies.receive("r", speech(pacing.chunk_samples))
    due = 2.0 - (planner.render_s + 0.1)

    assert planner.next(replies, due - 0.01) is None
    assert kind(planner.next(replies, due + 0.01)) == "speech"


def test_while_a_reply_plays_between_the_minimum_and_one_chunk_more_stays_queued() -> None:
    for minimum in (None, 0.1):
        pacing = Pacing(fps=25, chunk_frames=10, min_queued_video_s=minimum)
        planner = Planner(pacing, now=0.0)
        render = planner.render_s
        replies = Replies()
        replies.receive("r", speech(pacing.chunk_samples * 40))
        now, lowest, highest = 0.0, float("inf"), 0.0
        for step in range(30):
            while planner.next(replies, now) is None:
                now += 0.001
            plan = planner.next(replies, now)
            assert plan is not None
            assert plan.reply is not None
            plan.reply.take(pacing.chunk_samples)
            now += render
            before = planner.playout.lead(now)
            planner.place(now, pacing.chunk_frames, speech=True, opens_reply=False)
            if step >= 10:  # once the queue has filled from empty
                lowest = min(lowest, before)
                highest = max(highest, planner.playout.lead(now))
        margin = pacing.speech_margin
        assert margin - 0.002 <= lowest <= margin + 0.002
        assert abs(highest - (margin + pacing.chunk_seconds)) <= 0.002
