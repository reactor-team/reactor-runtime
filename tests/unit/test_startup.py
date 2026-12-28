"""The phases a model's startup is timed in."""

from __future__ import annotations

import asyncio

import pytest

from reactor_runtime import load_phase
from reactor_runtime.startup import MAX_PHASE_NAME_LENGTH, MAX_PHASES, StartupTimeline


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_phases_nest_under_the_one_that_is_open() -> None:
    clock = _Clock()
    startup = StartupTimeline(clock)
    with startup.phase("import"):
        clock.now += 1.0
    with startup.phase("load"):
        with load_phase("weights"):
            clock.now += 2.0
            with load_phase("download"):
                clock.now += 3.0
        with load_phase("compile"):
            clock.now += 4.0

    assert startup.detail() == {
        "total_ms": 10_000.0,
        "phases": [
            {"name": "import", "start_ms": 0.0, "duration_ms": 1_000.0, "part_of": ""},
            {"name": "load", "start_ms": 1_000.0, "duration_ms": 9_000.0, "part_of": ""},
            {"name": "weights", "start_ms": 1_000.0, "duration_ms": 5_000.0, "part_of": "load"},
            {"name": "download", "start_ms": 3_000.0, "duration_ms": 3_000.0, "part_of": "weights"},
            {"name": "compile", "start_ms": 6_000.0, "duration_ms": 4_000.0, "part_of": "load"},
        ],
    }


def test_a_phase_that_raises_is_timed_and_the_error_propagates() -> None:
    clock = _Clock()
    startup = StartupTimeline(clock)

    def load() -> None:
        with startup.phase("load"):
            clock.now += 1.0
            raise RuntimeError("no weights")

    with pytest.raises(RuntimeError, match="no weights"):
        load()
    assert [(p["name"], p["duration_ms"]) for p in startup.detail()["phases"]] == [("load", 1000.0)]


def test_a_phase_outside_a_startup_runs_untimed() -> None:
    ran = False
    with load_phase("weights"):
        ran = True
    assert ran


async def test_a_load_that_runs_on_a_worker_thread_is_timed() -> None:
    startup = StartupTimeline()

    def load() -> None:
        with load_phase("weights"):
            pass

    with startup.phase("load"):
        await asyncio.to_thread(load)
    assert [(p["name"], p["part_of"]) for p in startup.detail()["phases"]] == [
        ("load", ""),
        ("weights", "load"),
    ]


def test_a_phase_that_is_still_open_is_left_out() -> None:
    startup = StartupTimeline()
    with startup.phase("load"):
        assert startup.detail()["phases"] == []


def test_the_phases_and_their_names_are_bounded() -> None:
    startup = StartupTimeline()
    ran = 0
    for _ in range(MAX_PHASES + 5):
        with startup.phase("x" * (MAX_PHASE_NAME_LENGTH + 5)):
            ran += 1
    phases = startup.detail()["phases"]
    assert ran == MAX_PHASES + 5
    assert len(phases) == MAX_PHASES
    assert {len(p["name"]) for p in phases} == {MAX_PHASE_NAME_LENGTH}
