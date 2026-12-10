"""What a talking avatar renders next, and the playout clock it keeps."""

from __future__ import annotations

import numpy as np

from reactor_runtime.apps.avatar.planner import IDLE_MARGIN_S, Pacing, Plan, Planner, Playout
from reactor_runtime.apps.avatar.utterances import Replies

PACING = Pacing(fps=25, frames_per_call=10, speech_lead_s=1.5, listen_after_s=1.0)


def kind(plan: Plan | None) -> str:
    assert plan is not None
    return plan.kind


def speech(n: int) -> np.ndarray:
    return np.ones(n, dtype=np.int16)


def test_the_pacing_counts_samples_at_24_khz() -> None:
    assert PACING.samples_per_frame == 960
    assert PACING.call_samples == 9600
    assert PACING.call_seconds == 0.4


def test_the_playout_clock_queues_after_what_plays_and_cuts_at_a_flush() -> None:
    clock = Playout()

    assert clock.schedule(10.0, 0.4) == 10.0
    assert clock.schedule(10.1, 0.4) == 10.4
    assert abs(clock.lead(10.2) - 0.6) < 1e-9

    clock.cut(10.3)
    assert clock.lead(10.3) == 0.0


def test_a_call_s_worth_of_speech_is_rendered_next() -> None:
    planner = Planner(PACING, now=0.0)
    replies = Replies()
    replies.receive("r", speech(PACING.call_samples - 1))

    assert kind(planner.next(replies, 0.0)) == "silent"

    replies.receive("r", speech(1))
    plan = planner.next(replies, 0.0)
    assert plan is not None
    assert plan.kind == "speech"
    assert plan.reply is not None


def test_the_end_of_a_reply_is_rendered_even_short_of_a_call() -> None:
    planner = Planner(PACING, now=0.0)
    replies = Replies()
    replies.receive("r", speech(100))
    replies.end("r", now=0.0)

    plan = planner.next(replies, 0.0)
    assert plan is not None
    assert plan.kind == "speech"


def test_speech_waits_while_playout_is_far_enough_ahead() -> None:
    planner = Planner(PACING, now=0.0)
    planner.playout.schedule(0.0, 2.0)
    replies = Replies()
    replies.receive("r", speech(PACING.call_samples))

    assert planner.next(replies, 0.0) is None
    assert planner.next(replies, 0.6) is not None


def test_a_silent_call_waits_until_the_queued_video_runs_low() -> None:
    planner = Planner(PACING, now=0.0)
    planner.playout.schedule(0.0, 1.0)

    assert planner.next(Replies(), 0.0) is None
    due = 1.0 - planner.render_s - IDLE_MARGIN_S
    assert planner.next(Replies(), due + 0.01) is not None
    assert 0 < planner.wait(0.0) <= 0.1


def test_the_avatar_listens_after_a_quiet_spell_or_while_the_user_talks() -> None:
    planner = Planner(PACING, now=0.0)

    assert kind(planner.next(Replies(), 0.5)) == "silent"
    assert kind(planner.next(Replies(), 1.0)) == "listening"

    planner = Planner(PACING, now=0.0)
    planner.user_speaking = True
    assert kind(planner.next(Replies(), 0.0)) == "listening"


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


def test_an_interrupt_cuts_the_clock_and_turns_to_listening() -> None:
    planner = Planner(PACING, now=0.0)
    planner.place(0.0, 10, speech=True, opens_reply=True)

    planner.interrupted(0.2)

    assert planner.playout.lead(0.2) == 0.0
    assert kind(planner.next(Replies(), 0.2)) == "listening"
