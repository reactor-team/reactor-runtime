"""The replies a talking avatar says: their speech, their order, and how much of each played."""

from __future__ import annotations

import numpy as np
import pytest

from reactor_runtime.apps.avatar.utterances import Block, Replies, Reply


def samples(n: int, value: int = 1) -> np.ndarray:
    return np.full(n, value, dtype=np.int16)


def test_speech_is_taken_in_order_and_given_back_at_the_front() -> None:
    reply = Reply("r")
    reply.push(np.arange(10, dtype=np.int16))

    first = reply.take(4)
    reply.give_back(first[2:])

    assert first.tolist() == [0, 1, 2, 3]
    assert reply.take(10).tolist() == [2, 3, 4, 5, 6, 7, 8, 9]
    assert (reply.pending, reply.received) == (0, 10)


def test_peeking_leaves_the_speech_pending() -> None:
    reply = Reply("r")
    reply.push(samples(3, 1))
    reply.push(samples(3, 2))

    assert reply.peek(4).tolist() == [1, 1, 1, 2]
    assert reply.pending == 6


def test_the_position_counts_only_what_has_played() -> None:
    reply = Reply("r", blocks=[Block(10.0, 1.0), Block(11.0, 0.5)])

    assert reply.position(9.0) == 0.0
    assert reply.position(10.5) == 0.5
    assert reply.position(20.0) == 1.5


def test_a_reply_finishes_once_its_end_arrived_and_all_of_it_is_scheduled() -> None:
    reply = Reply("r", blocks=[Block(10.0, 1.0)])
    assert reply.finish_at() is None

    reply.ended = True
    reply.rendering = 5
    assert reply.finish_at() is None

    reply.rendering = 0
    assert reply.finish_at() == 11.0


def test_replies_play_strictly_in_arrival_order() -> None:
    replies = Replies()
    replies.receive("first", samples(0))
    replies.receive("second", samples(100))

    assert replies.next_speech() is None

    replies.receive("first", samples(10))
    first = replies.next_speech()
    assert first is not None
    assert first.id == "first"

    first.take(10)
    replies.end("first", now=0.0)
    second = replies.next_speech()
    assert second is not None
    assert second.id == "second"


def test_a_cleared_reply_takes_no_more_speech_and_no_turn() -> None:
    replies = Replies()
    reply = replies.receive("r", samples(10))
    reply.cleared = True
    reply.drop()

    replies.receive("r", samples(10))

    assert reply.pending == 0
    assert replies.next_speech() is None
    assert replies.active() == []


def test_stale_replies_are_forgotten_once_they_need_nothing_more() -> None:
    replies = Replies(keep_s=5.0)
    reported = replies.receive("reported", samples(10))
    reported.finished_reported = True
    replies.end("reported", now=0.0)
    replies.end("empty", now=0.0)
    replies.receive("open", samples(10))

    replies.forget_stale(now=4.0)
    assert len(replies) == 3

    replies.forget_stale(now=6.0)
    assert [r.id for r in replies] == ["open"]


def test_stopping_a_reply_cuts_its_speech_at_that_time() -> None:
    reply = Reply("r")
    reply.blocks = [Block(0.0, 0.4), Block(0.4, 0.4), Block(0.8, 0.4)]

    reply.stop_at(0.6)

    # Before: kept whole; straddling: cut at the time; at or after: gone.
    assert [(b.start, round(b.seconds, 6)) for b in reply.blocks] == [(0.0, 0.4), (0.4, 0.2)]
    assert reply.position(5.0) == pytest.approx(0.6)


def test_a_reply_kept_by_the_caller_is_not_forgotten() -> None:
    replies = Replies(keep_s=0.0)
    kept, other = (
        replies.receive("kept", np.ones(10, np.int16)),
        replies.receive("other", np.ones(10, np.int16)),
    )
    for reply in (kept, other):
        reply.cleared = True
        replies.end(reply.id, now=0.0)

    replies.forget_stale(1.0, keep=[kept])

    assert [r.id for r in replies] == ["kept"]
