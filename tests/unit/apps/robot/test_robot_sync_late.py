"""A late track is waited for until the deadline; then on_late repeats it, omits it or drops."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.sync import InputSynchronizer, OnLate
from reactor_runtime.core.values import InputFrame
from reactor_runtime.interface.events.errors import ApplicationError

DEADLINE_US = 20_000


class FakeClock:
    """A runtime clock, in seconds, that only moves when a test moves it."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance_us(self, us: int) -> None:
        self.now += us / 1_000_000


def _sync(
    on_late: OnLate, clock: FakeClock, deadline_us: int | None = DEADLINE_US
) -> InputSynchronizer:
    return InputSynchronizer(
        ("scene", "wrist"), ("state",), deadline_us=deadline_us, on_late=on_late, clock=clock
    )


def _complete(sync: InputSynchronizer, stamp: int, n: int) -> None:
    sync.push("scene", stamp, f"s{n}")
    sync.push("wrist", stamp, f"w{n}")
    sync.push("state", stamp, {"n": n})


class TestDeadline:
    @pytest.mark.parametrize("on_late", ["repeat_last", "partial", "drop"])
    def test_a_late_track_is_waited_for_until_the_deadline(self, on_late: OnLate) -> None:
        clock = FakeClock()
        sync = _sync(on_late, clock)
        _complete(sync, 1_000, 1)
        assert sync.take() is not None
        sync.push("scene", 2_000, "s2")
        sync.push("state", 2_000, {"n": 2})
        clock.advance_us(DEADLINE_US - 1)
        assert sync.take() is None
        sync.push("wrist", 2_000, "w2")
        taken = sync.take()
        assert taken is not None
        assert taken.frames == {"scene": "s2", "wrist": "w2"}
        assert taken.repeated == frozenset()
        assert taken.missing == frozenset()
        assert sync.stats().late == 0

    @pytest.mark.parametrize(
        ("on_late", "missing", "repeated"),
        [("partial", {"wrist"}, set()), ("repeat_last", set(), {"wrist"})],
    )
    def test_a_track_that_arrives_after_the_deadline_is_not_joined(
        self, on_late: OnLate, missing: set[str], repeated: set[str]
    ) -> None:
        clock = FakeClock()
        sync = _sync(on_late, clock)
        _complete(sync, 1_000, 1)
        assert sync.take() is not None
        sync.push("scene", 2_000, "s2")
        sync.push("state", 2_000, {"n": 2})
        clock.advance_us(DEADLINE_US + 1)
        sync.push("wrist", 2_000, "w2")
        taken = sync.take()
        assert taken is not None
        assert taken.missing == missing
        assert taken.repeated == repeated
        assert taken.frames.get("wrist") != "w2"
        assert sync.stats().late == 1

    def test_a_track_that_arrives_after_the_deadline_drops_the_capture(self) -> None:
        clock = FakeClock()
        sync = _sync("drop", clock)
        sync.push("scene", 2_000, "s2")
        sync.push("state", 2_000, {"n": 2})
        clock.advance_us(DEADLINE_US + 1)
        sync.push("wrist", 2_000, "w2")
        assert sync.take() is None
        assert sync.stats().late_dropped == 1

    def test_a_track_that_arrives_exactly_at_the_deadline_joins(self) -> None:
        clock = FakeClock()
        sync = _sync("drop", clock)
        sync.push("scene", 2_000, "s2")
        sync.push("state", 2_000, {"n": 2})
        clock.advance_us(DEADLINE_US)
        sync.push("wrist", 2_000, "w2")
        taken = sync.take()
        assert taken is not None
        assert taken.frames == {"scene": "s2", "wrist": "w2"}

    @pytest.mark.parametrize("on_late", ["repeat_last", "partial", "drop"])
    def test_a_closer_late_item_does_not_shadow_an_on_time_one(self, on_late: OnLate) -> None:
        clock = FakeClock()
        sync = InputSynchronizer(
            ("scene", "wrist"),
            ("state",),
            tolerance_us=5_000,
            deadline_us=DEADLINE_US,
            on_late=on_late,
            clock=clock,
        )
        sync.push("scene", 10_000, "s10")
        sync.push("state", 10_000, {"n": 10})
        clock.advance_us(5_000)
        sync.push("wrist", 8_000, "w8")
        clock.advance_us(20_000)
        sync.push("wrist", 10_000, "w10")
        taken = sync.take()
        assert taken is not None
        assert taken.frames == {"scene": "s10", "wrist": "w8"}
        assert taken.skew_us["wrist"] == -2_000
        assert taken.missing == frozenset()
        assert taken.repeated == frozenset()
        assert sync.stats().late == 0

    def test_with_a_zero_deadline_an_item_with_the_reference_joins(self) -> None:
        clock = FakeClock()
        sync = _sync("drop", clock, deadline_us=0)
        sync.push("scene", 2_000, "s2")
        sync.push("wrist", 2_000, "w2")
        sync.push("state", 2_000, {"n": 2})
        assert sync.take() is not None

    def test_the_deadline_runs_from_the_reference_items_arrival(self) -> None:
        clock = FakeClock()
        sync = _sync("partial", clock)
        sync.push("state", 2_000, {})
        sync.push("wrist", 2_000, "w")
        clock.advance_us(15_000)
        sync.push("scene", 2_000, "s")
        sync.push("scene", 3_000, "s3")
        assert sync.take() is not None
        clock.advance_us(DEADLINE_US - 1)
        assert sync.take() is None, "the scene frame stamped 3000 arrived less than 20 ms ago"
        clock.advance_us(1)
        taken = sync.take()
        assert taken is not None
        assert taken.capture_time_us == 3_000
        assert taken.missing == {"wrist", "state"}

    def test_an_explicit_arrival_time_is_used_instead_of_the_clock(self) -> None:
        clock = FakeClock()
        sync = _sync("partial", clock)
        sync.push("scene", 2_000, "s", arrived_at=clock.now - DEADLINE_US / 1_000_000)
        taken = sync.take()
        assert taken is not None
        assert taken.missing == {"wrist", "state"}

    def test_robot_stamps_are_never_compared_with_the_runtime_clock(self) -> None:
        clock = FakeClock(start=5.0)
        sync = _sync("partial", clock)
        far_future_stamp = 10**15
        sync.push("scene", far_future_stamp, "s")
        assert sync.take() is None
        clock.advance_us(DEADLINE_US)
        taken = sync.take()
        assert taken is not None
        assert taken.capture_time_us == far_future_stamp

    def test_without_a_deadline_on_late_never_applies(self) -> None:
        clock = FakeClock()
        sync = _sync("partial", clock, deadline_us=None)
        sync.push("scene", 2_000, "s")
        clock.advance_us(10**9)
        assert sync.take() is None
        assert sync.stats().late_dropped == 0

    def test_a_waiting_capture_does_not_hold_back_an_older_complete_one(self) -> None:
        clock = FakeClock()
        sync = _sync("drop", clock)
        _complete(sync, 1_000, 1)
        sync.push("scene", 2_000, "s2")
        taken = sync.take()
        assert taken is not None
        assert taken.capture_time_us == 1_000

    def test_a_newer_late_set_wins_over_an_older_complete_one(self) -> None:
        clock = FakeClock()
        sync = _sync("partial", clock)
        _complete(sync, 1_000, 1)
        sync.push("scene", 2_000, "s2")
        sync.push("state", 2_000, {"n": 2})
        clock.advance_us(DEADLINE_US)
        taken = sync.take()
        assert taken is not None
        assert taken.capture_time_us == 2_000
        assert taken.missing == {"wrist"}
        assert sync.stats().skipped == 1

    def test_a_negative_deadline_is_refused(self) -> None:
        with pytest.raises(ValueError, match="deadline is at least 0"):
            _sync("drop", FakeClock(), deadline_us=-1)

    def test_an_unknown_on_late_is_refused(self) -> None:
        with pytest.raises(ValueError, match="on_late must be one of"):
            _sync("wait", FakeClock())  # type: ignore[ty:invalid-argument-type]  # the refusal under test


class TestOnLate:
    """The three modes on the same input: wrist frame stamped 2000 never arrives."""

    def _late_wrist(self, on_late: OnLate) -> tuple[InputSynchronizer, FakeClock]:
        clock = FakeClock()
        sync = _sync(on_late, clock)
        _complete(sync, 1_000, 1)
        assert sync.take() is not None
        sync.push("scene", 2_000, "s2")
        sync.push("state", 2_000, {"n": 2})
        clock.advance_us(DEADLINE_US)
        return sync, clock

    def test_repeat_last_repeats_the_late_tracks_last_item(self) -> None:
        sync, _ = self._late_wrist("repeat_last")
        taken = sync.take()
        assert taken is not None
        assert taken.capture_time_us == 2_000
        assert taken.frames == {"scene": "s2", "wrist": "w1"}
        assert taken.data == {"state": {"n": 2}}
        assert taken.repeated == {"wrist"}
        assert taken.missing == frozenset()
        assert taken.skew_us == {"scene": 0, "wrist": -1_000, "state": 0}
        assert sync.stats().late == 1

    def test_repeat_last_keeps_repeating_until_a_new_item_joins(self) -> None:
        sync, clock = self._late_wrist("repeat_last")
        assert sync.take() is not None
        sync.push("scene", 3_000, "s3")
        sync.push("state", 3_000, {"n": 3})
        clock.advance_us(DEADLINE_US)
        taken = sync.take()
        assert taken is not None
        assert taken.frames["wrist"] == "w1"
        assert taken.repeated == {"wrist"}
        _complete(sync, 4_000, 4)
        taken = sync.take()
        assert taken is not None
        assert taken.frames["wrist"] == "w4"
        assert taken.repeated == frozenset()

    def test_repeat_last_drops_a_capture_with_nothing_to_repeat(self) -> None:
        clock = FakeClock()
        sync = _sync("repeat_last", clock)
        sync.push("scene", 2_000, "s2")
        sync.push("state", 2_000, {})
        clock.advance_us(DEADLINE_US)
        assert sync.take() is None
        assert sync.stats().late_dropped == 1
        assert sync.stats().buffered["scene"] == 0

    def test_repeat_last_forgets_its_items_on_reset(self) -> None:
        sync, _ = self._late_wrist("repeat_last")
        sync.reset()
        sync.push("scene", 2_000, "s2")
        sync.push("state", 2_000, {"n": 2})
        sync.push("scene", 3_000, "s3", arrived_at=0.0)
        assert sync.take() is None
        assert sync.stats().late_dropped == 1

    def test_partial_leaves_the_late_tracks_out(self) -> None:
        sync, _ = self._late_wrist("partial")
        taken = sync.take()
        assert taken is not None
        assert taken.capture_time_us == 2_000
        assert taken.frames == {"scene": "s2"}
        assert taken.data == {"state": {"n": 2}}
        assert taken.missing == {"wrist"}
        assert taken.repeated == frozenset()
        assert taken.skew_us == {"scene": 0, "state": 0}
        assert sync.stats().late == 1

    def test_drop_discards_the_capture(self) -> None:
        sync, _ = self._late_wrist("drop")
        assert sync.take() is None
        stats = sync.stats()
        assert stats.late_dropped == 1
        assert stats.late == 0
        assert stats.buffered["scene"] == 0
        sync.push("wrist", 2_000, "w2")
        assert sync.take() is None, "a track arriving after the deadline is not waited for"
        _complete(sync, 3_000, 3)
        taken = sync.take()
        assert taken is not None
        assert taken.capture_time_us == 3_000

    @pytest.mark.parametrize("on_late", ["repeat_last", "partial"])
    def test_a_late_set_trims_the_late_tracks_behind_it(self, on_late: OnLate) -> None:
        sync, _ = self._late_wrist(on_late)
        sync.push("wrist", 1_500, "w-old")
        sync.push("wrist", 9_000, "w-new")
        assert sync.take() is not None
        assert sync.stats().buffered["wrist"] == 1


class TwoCameras(MediaInput):
    scene: Video
    wrist: Video


class LatePolicy(ReactorRobotApp):
    media: TwoCameras
    sync_tolerance_ms = 0
    sync_deadline_ms = 0

    def generate(self, input: Observation, /) -> Actions:
        return Actions([[0.0]], dt_ms=10.0)


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(LatePolicy)


def _frame(stamp: int) -> InputFrame:
    return InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=stamp)


class TestAppSettings:
    def test_defaults_wait_without_a_deadline_and_drop(self) -> None:
        assert ReactorRobotApp.sync_deadline_ms is None
        assert ReactorRobotApp.on_late == "drop"

        class Plain(ReactorRobotApp):
            media: TwoCameras

        app = Plain()
        app._on_loop_ready()
        assert app._sync.deadline_us is None
        assert app._sync.on_late == "drop"

    def test_the_class_settings_reach_the_synchronizer(self) -> None:
        class Repeating(LatePolicy):
            sync_deadline_ms = 12.5
            on_late = "repeat_last"

        app = Repeating()
        app._on_loop_ready()
        assert app._sync.deadline_us == 12_500
        assert app._sync.on_late == "repeat_last"

    async def test_repeat_last_fills_observation_repeated(self) -> None:
        class Repeating(LatePolicy):
            on_late = "repeat_last"

        app = Repeating()
        app._on_loop_ready()
        # With a zero deadline only the items held when the reference frame
        # arrives join its capture, so they go in first.
        app._take_frame("wrist", _frame(1_000), None)
        app._observe(capture_time_us=1_000, state={"n": 1})
        app._take_frame("scene", _frame(1_000), None)
        first = await app.process_input()
        assert isinstance(first, Observation)
        app._observe(capture_time_us=2_000, state={"n": 2})
        app._take_frame("scene", _frame(2_000), None)
        obs = await app.process_input()
        assert isinstance(obs, Observation)
        assert obs.capture_time_us == 2_000
        assert set(obs.frames) == {"scene", "wrist"}
        assert obs.repeated == {"wrist"}
        assert obs.missing == frozenset()
        assert dict(obs.skew_us) == {"scene": 0, "wrist": -1_000}

    async def test_partial_fills_observation_missing(self) -> None:
        class Partial(LatePolicy):
            on_late = "partial"

        app = Partial()
        app._on_loop_ready()
        app._take_frame("scene", _frame(2_000), None)
        obs = await app.process_input()
        assert isinstance(obs, Observation)
        assert set(obs.frames) == {"scene"}
        assert dict(obs.state) == {}
        assert obs.missing == {"wrist", "state"}
        assert dict(obs.skew_us) == {"scene": 0}

    async def test_drop_leaves_no_observation(self) -> None:
        app = LatePolicy()
        app._on_loop_ready()
        app._take_frame("scene", _frame(2_000), None)
        app._observe(capture_time_us=2_000, state={})
        with pytest.raises(ApplicationError):
            await app.process_input()
        assert app._sync.stats().late_dropped == 1

    @pytest.mark.parametrize("deadline", [-1, float("inf"), float("nan"), True, "5"])
    def test_a_bad_deadline_fails_at_class_definition(self, deadline: object) -> None:
        with pytest.raises(TypeError, match="sync_deadline_ms must be None or a finite number"):

            class Bad(LatePolicy):
                sync_deadline_ms = deadline

    @pytest.mark.parametrize("value", ["wait", None, 3])
    def test_a_bad_on_late_fails_at_class_definition(self, value: object) -> None:
        with pytest.raises(TypeError, match="on_late must be one of"):

            class Bad(LatePolicy):
                on_late = value
