from __future__ import annotations

import threading
from typing import Any

import pytest

from reactor_runtime.core import (
    ClientTrackDirection,
    ConnId,
    FrameStage,
    MessageStage,
    TrackKind,
    TransportReading,
    TransportTrackReading,
)
from reactor_runtime.runner.client_stats import frame_stages_detail, message_stages_detail
from reactor_runtime.runner.runtime_stats import ModelInput, ModelOutput, to_detail


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


def test_a_declared_track_that_emitted_nothing_reads_zero(clock: _Clock) -> None:
    output = ModelOutput(clock)
    output.declare(["main_video", "main_audio"])
    clock.now += 5.0

    readings = output.take()

    assert readings == {
        "main_video": {"frames_emitted": 0.0, "frames_per_second": 0.0},
        "main_audio": {"frames_emitted": 0.0, "frames_per_second": 0.0},
    }


def test_frames_are_counted_in_frames_not_emissions(clock: _Clock) -> None:
    output = ModelOutput(clock)
    output.declare(["main_video"])
    for _ in range(5):
        clock.now += 1.0
        output.emitted("main_video", 30)

    video = output.take()["main_video"]

    assert video["frames_emitted"] == 150.0
    assert video["frames_per_second"] == pytest.approx(30.0)


def test_the_rate_and_the_longest_gap_cover_one_window(clock: _Clock) -> None:
    output = ModelOutput(clock)
    output.declare(["main_video"])
    output.emitted("main_video", 1)
    clock.now += 0.04
    output.emitted("main_video", 1)
    clock.now += 0.5  # a stall
    output.emitted("main_video", 1)
    clock.now += 0.46

    first = output.take()["main_video"]
    assert first["max_emit_interval_ms"] == pytest.approx(500.0)
    assert first["frames_per_second"] == pytest.approx(3.0)

    clock.now += 0.01
    output.emitted("main_video", 1)  # 470 ms after the last emission of the first window
    clock.now += 0.04
    output.emitted("main_video", 1)
    clock.now += 0.95

    second = output.take()["main_video"]
    # The 500 ms stall stays with the window that saw it. A gap that spans the
    # boundary is counted where it ends; the total runs for the whole session.
    assert second["max_emit_interval_ms"] == pytest.approx(470.0)
    assert second["frames_per_second"] == pytest.approx(2.0)
    assert second["frames_emitted"] == 5.0


def test_a_window_without_a_second_emission_reports_no_gap(clock: _Clock) -> None:
    output = ModelOutput(clock)
    output.emitted("main_video", 1)
    clock.now += 1.0
    output.take()
    clock.now += 1.0

    video = output.take()["main_video"]

    assert "max_emit_interval_ms" not in video
    # The track is still quiet, and how long it has been is the stall in progress.
    assert video["ms_since_last_emit"] == pytest.approx(2000.0)


def test_reset_starts_the_session_from_zero_without_a_gap_across_it(clock: _Clock) -> None:
    output = ModelOutput(clock)
    output.declare(["main_video"])
    output.emitted("main_video", 10)
    clock.now += 60.0  # the model waits for the next session's client
    output.reset()
    clock.now += 0.1
    output.emitted("main_video", 1)
    clock.now += 0.9

    video = output.take()["main_video"]

    assert video["frames_emitted"] == 1.0
    assert "max_emit_interval_ms" not in video


def test_the_first_emission_is_timed_from_the_session_start(clock: _Clock) -> None:
    output = ModelOutput(clock)
    output.declare(["main", "aux"])
    output.reset()
    clock.now += 3.0
    output.emitted("main", 1)
    clock.now += 1.0
    output.emitted("main", 1)
    for _ in range(2):
        readings = output.take()
        assert readings["main"]["time_to_first_emit_ms"] == pytest.approx(3_000.0)
        assert "time_to_first_emit_ms" not in readings["aux"]
    output.reset()
    assert "time_to_first_emit_ms" not in output.take()["main"]


def test_emissions_from_several_threads_are_all_counted() -> None:
    output = ModelOutput()
    threads = [
        threading.Thread(target=lambda: [output.emitted("main_video", 1) for _ in range(5000)])
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert output.take()["main_video"]["frames_emitted"] == 20000.0


def test_an_emission_of_another_session_is_not_counted() -> None:
    output = ModelOutput()
    output.reset(session=2)

    output.emitted("main_video", 5, session=1)
    output.emitted("main_video", 2, session=2)
    # An emitter that does not count sessions is counted as it comes.
    output.emitted("main_video", 1)

    assert output.take()["main_video"]["frames_emitted"] == 3.0


def test_the_clock_is_read_under_the_lock() -> None:
    # A time taken before the lock could be stored after a later one from
    # another thread, which would corrupt the gaps between emissions.
    output = ModelOutput()

    def clock() -> float:
        assert output._lock.locked(), "the clock was read outside the lock"
        return 100.0

    output._clock = clock

    output.emitted("main_video", 1)
    output.take()
    output.reset()


def _reading() -> TransportReading:
    return TransportReading(
        metrics={"connection_rtt_ms": 50.0, "available_outgoing_bitrate_bps": 2_000_000.0},
        tracks=(
            TransportTrackReading(
                track_name="main_video",
                kind=TrackKind.VIDEO,
                direction=ClientTrackDirection.RECVONLY,
                codec="VP9",
                metrics={"bitrate_bps": 1_000_000.0, "frames_per_second": 30.0},
                frame_stages=(
                    FrameStage("encode", total_ms=60.0, frames=30),
                    FrameStage("output_pacing", total_ms=float("nan"), frames=30),
                ),
            ),
            TransportTrackReading(
                track_name="mic",
                kind=None,
                direction=ClientTrackDirection.SENDONLY,
            ),
        ),
    )


def _detail(*readings: tuple[ConnId, TransportReading]) -> dict[str, Any]:
    return to_detail(
        observed_at_ms=1_700_000_000_000,
        model_output={"main_video": {"frames_emitted": 30.0}},
        output_kinds={"main_video": TrackKind.VIDEO},
        readings=readings,
    )


def test_a_reading_is_shaped_like_a_client_reading() -> None:
    detail = _detail((ConnId(7), _reading()))

    assert detail["observed_at"] == 1_700_000_000_000
    assert detail["model_output"] == [
        {
            "track_name": "main_video",
            "kind": "video",
            # What the model sends, the client receives.
            "direction": "recvonly",
            "metrics": {"frames_emitted": 30.0},
        }
    ]
    assert detail["connection_stats"] == [
        {
            "conn_id": 7,
            "metrics": {"connection_rtt_ms": 50.0, "available_outgoing_bitrate_bps": 2_000_000.0},
            "track_stats": [
                {
                    "track_name": "main_video",
                    "kind": "video",
                    "direction": "recvonly",
                    "codec": "VP9",
                    "metrics": {"bitrate_bps": 1_000_000.0, "frames_per_second": 30.0},
                    # A time JSON cannot carry is left out.
                    "frame_stages": [{"name": "encode", "total_ms": 60.0, "frames": 30}],
                },
                {
                    "track_name": "mic",
                    "kind": "",
                    "direction": "sendonly",
                    "codec": "",
                    "metrics": {},
                    "frame_stages": [],
                },
            ],
            "message_stages": [],
        }
    ]


def test_a_reading_with_no_connections_carries_the_model_output_alone() -> None:
    detail = _detail()

    assert detail["connection_stats"] == []
    assert len(detail["model_output"]) == 1
    assert detail["model_input"] == []


def test_a_reading_carries_each_input_track_as_the_client_sends_it() -> None:
    detail = to_detail(
        observed_at_ms=0,
        model_output={},
        output_kinds={},
        readings=(),
        model_input={"mic": {"frames_received": 130.0, "frames_dropped": 2.0}},
        input_kinds={"mic": TrackKind.AUDIO},
    )

    assert detail["model_input"] == [
        {
            "track_name": "mic",
            "kind": "audio",
            # What the model receives, the client sends.
            "direction": "sendonly",
            "metrics": {"frames_received": 130.0, "frames_dropped": 2.0},
        }
    ]


def test_model_input_counts_received_and_dropped_frames_per_track() -> None:
    counts = ModelInput()
    counts.declare(["mic", "camera"])
    for dropped in (0, 0, 1, 2):
        counts.received("mic", dropped)

    assert counts.take() == {
        "mic": {"frames_received": 4.0, "frames_dropped": 3.0},
        # A declared track that received nothing reads zero rather than being absent.
        "camera": {"frames_received": 0.0, "frames_dropped": 0.0},
    }


def test_model_input_counts_run_for_the_session_and_reset_with_it() -> None:
    counts = ModelInput()
    counts.declare(["mic"])
    counts.received("mic", 1)
    counts.take()
    counts.received("mic", 0)

    assert counts.take()["mic"] == {"frames_received": 2.0, "frames_dropped": 1.0}
    counts.reset()
    assert counts.take()["mic"] == {"frames_received": 0.0, "frames_dropped": 0.0}


def test_values_json_cannot_carry_are_left_out() -> None:
    reading = TransportReading(metrics={"connection_rtt_ms": float("nan"), "dropped_frames": 2.0})

    detail = _detail((ConnId(7), reading))

    assert detail["connection_stats"][0]["metrics"] == {"dropped_frames": 2.0}


def test_a_connections_message_stages_ride_its_reading() -> None:
    reading = TransportReading(
        message_stages=(
            MessageStage("reassembly", total_ms=60.0, messages=2),
            MessageStage("send", total_ms=float("nan"), messages=2),
        )
    )

    [connection] = _detail((ConnId(7), reading))["connection_stats"]

    # A time JSON cannot carry is left out.
    assert connection["message_stages"] == [{"name": "reassembly", "total_ms": 60.0, "messages": 2}]


def test_a_part_carries_the_stage_it_is_inside_and_a_stage_of_its_own_does_not() -> None:
    assert frame_stages_detail(
        [FrameStage("delivery", 3.0, 1), FrameStage("to_rgb", 1.0, 1, part_of="delivery")]
    ) == [
        {"name": "delivery", "total_ms": 3.0, "frames": 1},
        {"name": "to_rgb", "total_ms": 1.0, "frames": 1, "part_of": "delivery"},
    ]
    assert message_stages_detail([MessageStage("lock_wait", 1.0, 1, part_of="dispatch")]) == [
        {"name": "lock_wait", "total_ms": 1.0, "messages": 1, "part_of": "dispatch"}
    ]
