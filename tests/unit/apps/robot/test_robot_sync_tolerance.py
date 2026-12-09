"""Tracks stamped independently join one capture when their stamps are within the tolerance."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.app import SYNC_TOLERANCE_MS
from reactor_runtime.apps.robot.sync import InputSynchronizer
from reactor_runtime.core.values import InputFrame
from reactor_runtime.interface.events.errors import ApplicationError

TOLERANCE_US = 5_000


def _sync(tolerance_us: int = TOLERANCE_US, reference: str | None = None) -> InputSynchronizer:
    return InputSynchronizer(
        ("scene", "wrist"), ("state",), reference=reference, tolerance_us=tolerance_us
    )


class TestSynchronizerTolerance:
    def test_independent_stamps_within_the_tolerance_form_a_set_with_their_skew(self) -> None:
        sync = _sync()
        sync.push("scene", 10_000, "s")
        sync.push("wrist", 13_000, "w")
        sync.push("state", 6_500, {"t": 1})
        taken = sync.take()
        assert taken is not None
        assert taken.capture_time_us == 10_000
        assert taken.frames == {"scene": "s", "wrist": "w"}
        assert taken.data == {"state": {"t": 1}}
        assert taken.skew_us == {"scene": 0, "wrist": 3_000, "state": -3_500}

    def test_the_tolerance_is_inclusive(self) -> None:
        sync = _sync()
        sync.push("scene", 10_000, "s")
        sync.push("wrist", 15_000, "w")
        sync.push("state", 5_000, {})
        taken = sync.take()
        assert taken is not None
        assert taken.skew_us == {"scene": 0, "wrist": 5_000, "state": -5_000}

    def test_a_stamp_beyond_the_tolerance_does_not_join(self) -> None:
        sync = _sync()
        sync.push("scene", 10_000, "s")
        sync.push("wrist", 15_001, "w")
        sync.push("state", 10_000, {})
        assert sync.take() is None

    def test_the_closest_item_wins_and_the_newer_one_on_a_tie(self) -> None:
        sync = _sync()
        sync.push("scene", 10_000, "s")
        sync.push("wrist", 7_000, "w-far")
        sync.push("wrist", 11_000, "w-near")
        sync.push("state", 8_000, {"t": "older"})
        sync.push("state", 12_000, {"t": "newer"})
        taken = sync.take()
        assert taken is not None
        assert taken.frames["wrist"] == "w-near"
        assert taken.data["state"] == {"t": "newer"}
        assert taken.skew_us == {"scene": 0, "wrist": 1_000, "state": 2_000}

    def test_zero_tolerance_still_asks_for_equal_stamps(self) -> None:
        sync = _sync(tolerance_us=0)
        sync.push("scene", 10_000, "s")
        sync.push("wrist", 10_001, "w")
        sync.push("state", 10_000, {})
        assert sync.take() is None

    def test_a_negative_tolerance_is_refused(self) -> None:
        with pytest.raises(ValueError, match="tolerance is at least 0"):
            _sync(tolerance_us=-1)

    def test_the_reference_track_defines_the_capture_stamp(self) -> None:
        sync = _sync(reference="state")
        sync.push("scene", 10_000, "s")
        sync.push("wrist", 11_000, "w")
        sync.push("state", 12_000, {})
        taken = sync.take()
        assert taken is not None
        assert sync.reference == "state"
        assert taken.capture_time_us == 12_000
        assert taken.skew_us == {"scene": -2_000, "wrist": -1_000, "state": 0}

    def test_an_item_newer_than_the_set_is_trimmed_once_used(self) -> None:
        sync = _sync()
        sync.push("scene", 10_000, "s1")
        sync.push("wrist", 13_000, "w1")
        sync.push("state", 10_000, {})
        assert sync.take() is not None
        assert sync.stats().buffered == {"scene": 0, "wrist": 0, "state": 0}

        sync.push("scene", 14_000, "s2")
        sync.push("state", 14_000, {})
        assert sync.take() is None, "the wrist frame of the last set is not used twice"

    def test_an_item_older_than_one_already_used_is_never_joined(self) -> None:
        sync = _sync()
        sync.push("scene", 10_000, "s1")
        sync.push("wrist", 13_000, "w1")
        sync.push("state", 10_000, {})
        assert sync.take() is not None

        sync.push("wrist", 12_000, "late")
        sync.push("scene", 14_000, "s2")
        sync.push("state", 14_000, {})
        assert sync.take() is None
        sync.push("wrist", 15_000, "w2")
        taken = sync.take()
        assert taken is not None
        assert taken.frames["wrist"] == "w2"

    def test_reset_forgets_the_items_used(self) -> None:
        sync = _sync()
        sync.push("scene", 10_000, "s1")
        sync.push("wrist", 13_000, "w1")
        sync.push("state", 10_000, {})
        assert sync.take() is not None
        sync.reset()
        sync.push("scene", 9_000, "s0")
        sync.push("wrist", 12_000, "w0")
        sync.push("state", 9_000, {})
        taken = sync.take()
        assert taken is not None
        assert taken.skew_us["wrist"] == 3_000

    def test_captures_at_a_steady_offset_join_one_to_one(self) -> None:
        sync = _sync()
        stamps = []
        for n in range(3):
            base = 100_000 + n * 33_000
            sync.push("scene", base, f"s{n}")
            sync.push("wrist", base + 4_000, f"w{n}")
            sync.push("state", base - 2_000, {"n": n})
            taken = sync.take()
            assert taken is not None
            assert taken.frames == {"scene": f"s{n}", "wrist": f"w{n}"}
            assert taken.data["state"] == {"n": n}
            assert taken.skew_us == {"scene": 0, "wrist": 4_000, "state": -2_000}
            stamps.append(taken.capture_time_us)
        assert stamps == [100_000, 133_000, 166_000]


class TwoCameras(MediaInput):
    scene: Video
    wrist: Video


class TolerantPolicy(ReactorRobotApp):
    media: TwoCameras

    def generate(self, input: Observation, /) -> Actions:
        return Actions([[0.0]], dt_ms=10.0)


class WristReference(TolerantPolicy):
    sync_reference = "wrist"
    sync_tolerance_ms = 2.5


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(TolerantPolicy)


def _frame(stamp: int) -> InputFrame:
    return InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=stamp)


class TestAppSettings:
    def test_defaults(self) -> None:
        assert SYNC_TOLERANCE_MS == 5
        app = TolerantPolicy()
        app._on_loop_ready()
        assert app._sync.reference == "scene"
        assert app._sync.tolerance_us == 5_000

    def test_the_class_settings_reach_the_synchronizer(self) -> None:
        app = WristReference()
        app._on_loop_ready()
        assert app._sync.reference == "wrist"
        assert app._sync.tolerance_us == 2_500

    async def test_the_observation_carries_each_cameras_skew(self) -> None:
        app = TolerantPolicy()
        app._on_loop_ready()
        app._take_frame("scene", _frame(50_000), None)
        app._take_frame("wrist", _frame(46_000), None)
        app._observe(capture_time_us=52_000, state={"joints": [1.0]})
        obs = await app.process_input()
        assert isinstance(obs, Observation)
        assert obs.capture_time_us == 50_000
        assert dict(obs.skew_us) == {"scene": 0, "wrist": -4_000}
        assert dict(obs.state) == {"joints": [1.0]}

    async def test_a_frame_beyond_the_tolerance_leaves_no_observation(self) -> None:
        app = TolerantPolicy()
        app._on_loop_ready()
        app._take_frame("scene", _frame(50_000), None)
        app._take_frame("wrist", _frame(56_000), None)
        app._observe(capture_time_us=50_000, state={})
        with pytest.raises(ApplicationError):
            await app.process_input()

    async def test_the_state_may_be_the_reference(self) -> None:
        class StateReference(TolerantPolicy):
            sync_reference = "state"

        app = StateReference()
        app._on_loop_ready()
        app._take_frame("scene", _frame(50_000), None)
        app._take_frame("wrist", _frame(51_000), None)
        app._observe(capture_time_us=53_000, state={})
        obs = await app.process_input()
        assert isinstance(obs, Observation)
        assert obs.capture_time_us == 53_000
        assert dict(obs.skew_us) == {"scene": -3_000, "wrist": -2_000}

    @pytest.mark.parametrize("reference", ["top", 3])
    def test_a_reference_that_is_not_a_track_fails_at_class_definition(
        self, reference: object
    ) -> None:
        with pytest.raises(TypeError, match="sync_reference must be one of its tracks"):

            class Bad(TolerantPolicy):
                sync_reference = reference

    @pytest.mark.parametrize("tolerance", [-1, float("inf"), float("nan"), True, "5"])
    def test_a_tolerance_that_is_not_a_finite_non_negative_number_fails(
        self, tolerance: object
    ) -> None:
        with pytest.raises(TypeError, match="sync_tolerance_ms must be a finite number"):

            class Bad(TolerantPolicy):
                sync_tolerance_ms = tolerance
