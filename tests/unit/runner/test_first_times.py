"""When a session, and each of its connections, reached its first events."""

from __future__ import annotations

from collections.abc import Mapping

from reactor_runtime.core import ConnId, TransportReading
from reactor_runtime.runner.first_times import FIRST_COMMAND, FIRST_MEDIA, FirstTimes

A, B = ConnId(1002), ConnId(1003)


class _Clock:
    def __init__(self) -> None:
        self.now = 50.0

    def __call__(self) -> float:
        return self.now


def _metrics(times: FirstTimes, conn_id: ConnId) -> Mapping[str, float]:
    [(_, reading)] = times.merge([(conn_id, TransportReading(metrics={"connection_rtt_ms": 9.0}))])
    return reading.metrics


def test_each_time_runs_from_the_session_start_and_only_the_first_counts() -> None:
    clock = _Clock()
    times = FirstTimes(clock)
    times.reset()
    clock.now += 2.0
    times.connected(A)
    clock.now += 1.0
    times.reached(A, FIRST_COMMAND)
    clock.now += 4.0
    times.reached(A, FIRST_COMMAND)
    times.reached(A, FIRST_MEDIA)

    expected = {
        "connection_rtt_ms": 9.0,
        "time_to_connection_ms": 2_000.0,
        "time_to_first_command_ms": 3_000.0,
        "time_to_first_media_ms": 7_000.0,
    }
    assert _metrics(times, A) == expected
    assert _metrics(times, A) == expected, "a later reading must repeat the times"


def test_connections_keep_their_own_times_and_share_the_first_step() -> None:
    clock = _Clock()
    times = FirstTimes(clock)
    times.reset()
    times.connected(A)
    clock.now += 1.0
    times.connected(B)
    clock.now += 5.0
    times.step_finished(0.5)
    clock.now += 1.0
    times.step_finished(0.1)

    step = {"time_to_first_step_ms": 6_000.0, "first_step_ms": 500.0}
    assert _metrics(times, A) == {"connection_rtt_ms": 9.0, "time_to_connection_ms": 0.0, **step}
    assert _metrics(times, B) == {
        "connection_rtt_ms": 9.0,
        "time_to_connection_ms": 1_000.0,
        **step,
    }


def test_a_step_that_was_not_timed_reports_when_it_finished_alone() -> None:
    times = FirstTimes(_Clock())
    times.step_finished(None)
    assert _metrics(times, A) == {"connection_rtt_ms": 9.0, "time_to_first_step_ms": 0.0}


def test_a_connection_that_closed_or_never_opened_holds_nothing() -> None:
    times = FirstTimes(_Clock())
    times.connected(A)
    times.forget(A)
    times.reached(A, FIRST_MEDIA)
    times.reached(B, FIRST_MEDIA)
    assert _metrics(times, A) == {"connection_rtt_ms": 9.0}
    assert _metrics(times, B) == {"connection_rtt_ms": 9.0}


def test_reset_drops_the_session_before() -> None:
    times = FirstTimes(_Clock())
    times.connected(A)
    times.step_finished(1.0)
    times.reset()
    assert _metrics(times, A) == {"connection_rtt_ms": 9.0}


def test_an_event_stamped_before_the_start_reads_zero() -> None:
    clock = _Clock()
    times = FirstTimes(clock)
    times.reset()
    times.connected(A)
    times.reached(A, FIRST_COMMAND, clock.now - 1.0)
    assert _metrics(times, A)["time_to_first_command_ms"] == 0.0
