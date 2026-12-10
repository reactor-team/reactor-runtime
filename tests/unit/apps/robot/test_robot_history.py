"""history keeps a window of past frames and states, 1 / fps apart; history_fill fills its start."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.history import HISTORY_MAX_ITEMS, HistoryWindow
from reactor_runtime.apps.robot.roles import OPERATOR, ROBOT
from reactor_runtime.core.model import ClientDisconnected, SessionStarted
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.events.errors import ApplicationError

PERIOD_US = 100_000


class TestHistoryWindow:
    def _history(self, length: int = 3, **kwargs: object) -> HistoryWindow:
        return HistoryWindow(("scene", "state"), length=length, period_us=PERIOD_US, **kwargs)  # type: ignore[ty:invalid-argument-type]  # the options under test

    def test_slots_are_one_period_apart_oldest_first(self) -> None:
        history = self._history()
        for n in range(6):
            history.push("scene", n * 50_000, f"s{n}")
        assert history.window("scene", 250_000, 250_000, "s5") == ("s1", "s3", "s5")

    def test_a_slot_takes_the_item_nearest_its_instant(self) -> None:
        history = self._history()
        history.push("scene", 0, "a")
        history.push("scene", 140_000, "b")
        history.push("scene", 160_000, "c")
        assert history.window("scene", 200_000, 200_000, "d") == ("a", "b", "d")

    def test_of_several_items_in_the_half_period_after_the_instant_the_nearest_wins(
        self,
    ) -> None:
        history = self._history(length=2)
        for stamp, name in ((60_000, "a"), (110_000, "b"), (145_000, "c"), (200_000, "d")):
            history.push("scene", stamp, name)
        assert history.window("scene", 200_000, 200_000, "d") == ("b", "d")

    def test_with_nothing_before_the_instant_the_first_item_after_it_wins(self) -> None:
        history = self._history(length=2)
        for stamp, name in ((110_000, "b"), (145_000, "c"), (200_000, "d")):
            history.push("scene", stamp, name)
        assert history.window("scene", 200_000, 200_000, "d") == ("b", "d")

    def test_an_item_up_to_half_a_period_after_the_instant_fills_it(self) -> None:
        history = self._history()
        history.push("scene", 130_000, "a")
        assert history.window("scene", 200_000, 200_000, "b") == ("a", "a", "b")

    def test_of_two_equally_near_items_the_older_wins(self) -> None:
        history = self._history(length=2)
        history.push("scene", 50_000, "a")
        history.push("scene", 150_000, "b")
        assert history.window("scene", 200_000, 200_000, "c") == ("a", "c")

    def test_a_track_slower_than_the_period_repeats_its_item(self) -> None:
        history = self._history(length=4)
        history.push("scene", 0, "a")
        history.push("scene", 300_000, "b")
        assert history.window("scene", 300_000, 300_000, "b") == ("a", "a", "a", "b")

    def test_pad_oldest_repeats_the_oldest_item_found(self) -> None:
        history = self._history(length=4)
        history.push("scene", 100_000, "a")
        history.push("scene", 200_000, "b")
        assert history.window("scene", 200_000, 200_000, "b") == ("a", "a", "a", "b")

    def test_pad_oldest_with_nothing_older_repeats_the_capture(self) -> None:
        history = self._history()
        assert history.window("scene", 0, 0, "a") == ("a", "a", "a")

    def test_wait_gives_no_window_until_the_track_goes_back_far_enough(self) -> None:
        history = self._history(fill="wait")
        history.push("scene", 100_000, "a")
        history.push("scene", 200_000, "b")
        assert history.window("scene", 200_000, 200_000, "b") is None
        history.push("scene", 300_000, "c")
        assert history.window("scene", 300_000, 300_000, "c") == ("a", "b", "c")

    def test_an_item_that_does_not_fit_ends_the_window(self) -> None:
        history = self._history(length=4)
        history.push("scene", 0, "small")
        history.push("scene", 100_000, "big-1")
        assert history.window(
            "scene", 200_000, 200_000, "big-2", fits=lambda old, new: old[:3] == new[:3]
        ) == ("big-1", "big-1", "big-1", "big-2")

    def test_a_push_drops_what_no_window_needs(self) -> None:
        history = self._history()
        for n in range(20):
            history.push("scene", n * PERIOD_US, n)
        assert history.held() == 3
        assert history.window("scene", 19 * PERIOD_US, 19 * PERIOD_US, 19) == (17, 18, 19)

    def test_lag_keeps_room_for_a_capture_behind_the_newest_item(self) -> None:
        history = self._history(lag_us=2 * PERIOD_US)
        for n in range(20):
            history.push("scene", n * PERIOD_US, n)
        assert history.held() == 5
        assert history.window("scene", 17 * PERIOD_US, 17 * PERIOD_US, 17) == (15, 16, 17)

    def test_max_items_bounds_a_track(self) -> None:
        history = self._history(max_items=4)
        for n in range(10):
            history.push("state", 1_000_000 + n, n)
        assert history.held() == 4

    def test_expired_items_are_dropped_before_the_track_is_thinned(self) -> None:
        history = self._history(max_items=4)
        for stamp in (0, 100_000, 200_000, 220_000):
            history.push("scene", stamp, stamp)
        # 0 is still needed for a capture at 220_000; a capture at 350_000 needs
        # nothing before 100_000, so the push leaves four live items, within the cap.
        history.push("scene", 350_000, 350_000)
        assert history._tracks["scene"].stamps == [100_000, 200_000, 220_000, 350_000]

    def test_a_track_faster_than_max_items_is_thinned_not_cut_short(self) -> None:
        period_us = 10_000_000
        frame_us = 16_667
        history = HistoryWindow(("scene",), length=3, period_us=period_us)
        frames = 2 * period_us // frame_us + 2
        for n in range(frames):
            history.push("scene", n * frame_us, n * frame_us)
        newest = (frames - 1) * frame_us
        assert history.held() <= HISTORY_MAX_ITEMS
        window = history.window("scene", newest, newest, newest)
        assert window is not None
        oldest, middle, _ = window
        span_step = 2 * period_us // HISTORY_MAX_ITEMS + frame_us
        assert abs(oldest - (newest - 2 * period_us)) <= span_step
        assert abs(middle - (newest - period_us)) <= span_step

    def test_reset_drops_everything(self) -> None:
        history = self._history()
        history.push("scene", 0, "a")
        history.push("state", 0, {})
        history.reset()
        assert history.held() == 0

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"length": 0}, "at least 1 slot"),
            ({"period_us": 0}, "period is at least 1"),
            ({"fill": "zeros"}, "fill must be one of"),
            ({"lag_us": -1}, "lag is at least 0"),
            ({"max_items": 0}, "keeps at least 1 item"),
        ],
    )
    def test_bad_arguments_are_refused(self, kwargs: dict[str, object], match: str) -> None:
        arguments: dict[str, object] = {"length": 3, "period_us": PERIOD_US, **kwargs}
        with pytest.raises(ValueError, match=match):
            HistoryWindow(("scene",), **arguments)  # type: ignore[ty:invalid-argument-type]  # the refusal under test


class Cameras(MediaInput):
    scene: Video
    wrist: Video


class HistoryPolicy(ReactorRobotApp):
    media: Cameras
    fps = 10
    history = 3
    sync_tolerance_ms = 0

    def generate(self, input: Observation, /) -> Actions:
        return Actions([[0.0]], dt_ms=10.0)


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(HistoryPolicy)


def _frame(stamp: int, value: int, height: int = 4, width: int = 6) -> InputFrame:
    return InputFrame(
        data=np.full((height, width, 3), value, dtype=np.uint8), capture_time_us=stamp
    )


def _capture(app: ReactorRobotApp, stamp: int, value: int) -> None:
    app._take_frame("scene", _frame(stamp, value), None)
    app._take_frame("wrist", _frame(stamp, value + 100), None)
    app._observe(capture_time_us=stamp, state={"joints": [value, -value]})


async def _observation(app: ReactorRobotApp) -> Observation:
    obs = await app.process_input()
    assert isinstance(obs, Observation)
    return obs


class TestApp:
    def test_the_default_is_one_instant(self) -> None:
        assert ReactorRobotApp.history == 1
        assert ReactorRobotApp.history_fill == "pad_oldest"

    async def test_history_one_keeps_single_frames(self) -> None:
        class Single(ReactorRobotApp):
            media: Cameras

        app = Single()
        app._on_loop_ready()
        assert app._history is None
        _capture(app, 1_000, 1)
        obs = await _observation(app)
        assert obs.frames["scene"].shape == (4, 6, 3)
        assert dict(obs.state) == {"joints": [1, -1]}

    async def test_frames_and_state_gain_the_history_dimension(self) -> None:
        app = HistoryPolicy()
        app._on_loop_ready()
        for n in range(5):
            _capture(app, 1_000_000 + n * 50_000, n)
        obs = await _observation(app)
        assert obs.capture_time_us == 1_200_000
        assert obs.frames["scene"].shape == (3, 4, 6, 3)
        assert [int(f[0, 0, 0]) for f in obs.frames["scene"]] == [0, 2, 4]
        assert [int(f[0, 0, 0]) for f in obs.frames["wrist"]] == [100, 102, 104]
        assert dict(obs.state) == {"joints": [[0, 0], [2, -2], [4, -4]]}
        assert dict(obs.skew_us) == {"scene": 0, "wrist": 0}

    async def test_pad_oldest_fills_the_start_of_a_session(self) -> None:
        app = HistoryPolicy()
        app._on_loop_ready()
        _capture(app, 1_000_000, 7)
        obs = await _observation(app)
        assert obs.frames["scene"].shape == (3, 4, 6, 3)
        assert [int(f[0, 0, 0]) for f in obs.frames["scene"]] == [7, 7, 7]
        assert dict(obs.state) == {"joints": [[7, -7]] * 3}

    async def test_wait_refuses_until_the_window_is_full(self) -> None:
        class Waiting(HistoryPolicy):
            history_fill = "wait"

        app = Waiting()
        app._on_loop_ready()
        _capture(app, 1_000_000, 0)
        with pytest.raises(ApplicationError, match="no observation"):
            await app.process_input()
        _capture(app, 1_100_000, 1)
        with pytest.raises(ApplicationError, match="no observation"):
            await app.process_input()
        _capture(app, 1_200_000, 2)
        obs = await _observation(app)
        assert [int(f[0, 0, 0]) for f in obs.frames["scene"]] == [0, 1, 2]

    async def test_a_frame_size_change_pads_from_the_new_size(self) -> None:
        app = HistoryPolicy()
        app._on_loop_ready()
        _capture(app, 1_000_000, 0)
        app._take_frame("scene", _frame(1_100_000, 1, height=8), None)
        app._take_frame("wrist", _frame(1_100_000, 101), None)
        app._observe(capture_time_us=1_100_000, state={"joints": [1, -1]})
        obs = await _observation(app)
        assert obs.frames["scene"].shape == (3, 8, 6, 3)
        assert [int(f[0, 0, 0]) for f in obs.frames["scene"]] == [1, 1, 1]
        assert [int(f[0, 0, 0]) for f in obs.frames["wrist"]] == [100, 100, 101]

    async def test_a_state_key_missing_at_an_instant_is_none(self) -> None:
        app = HistoryPolicy()
        app._on_loop_ready()
        app._take_frame("scene", _frame(1_000_000, 0), None)
        app._take_frame("wrist", _frame(1_000_000, 100), None)
        app._observe(capture_time_us=1_000_000, state={"joints": [0]})
        app._take_frame("scene", _frame(1_100_000, 1), None)
        app._take_frame("wrist", _frame(1_100_000, 101), None)
        app._observe(capture_time_us=1_100_000, state={"joints": [1], "gripper": 0.5})
        obs = await _observation(app)
        assert dict(obs.state) == {"joints": [[0], [0], [1]], "gripper": [None, None, 0.5]}

    async def test_a_missing_camera_has_no_window(self) -> None:
        class Partial(HistoryPolicy):
            sync_deadline_ms = 0
            on_late = "partial"

        app = Partial()
        app._on_loop_ready()
        app._observe(capture_time_us=1_000_000, state={"joints": [0]})
        app._take_frame("scene", _frame(1_000_000, 0), None)
        obs = await _observation(app)
        assert set(obs.frames) == {"scene"}
        assert obs.missing == {"wrist"}
        assert obs.frames["scene"].shape == (3, 4, 6, 3)

    async def test_the_robot_leaving_drops_the_window(self) -> None:
        app = HistoryPolicy()
        app._on_loop_ready()
        app._roles[ConnId(1)] = ROBOT
        app._roles[ConnId(2)] = OPERATOR
        _capture(app, 1_000_000, 0)
        _capture(app, 1_100_000, 1)
        await app._dispatch_reactor_event(ClientDisconnected(ConnId(1), 1))
        assert app._history is not None
        assert app._history.held() == 0
        # The robot that connects next starts on its own clock.
        _capture(app, 5_000, 5)
        obs = await _observation(app)
        assert [int(f[0, 0, 0]) for f in obs.frames["scene"]] == [5, 5, 5]

    async def test_session_events_drop_the_window(self) -> None:
        app = HistoryPolicy()
        app._on_loop_ready()
        app.bind_output(
            broadcast=lambda message: None,
            addressed=lambda conn, message, request: None,
            media=lambda chunk: None,
            step=lambda step: None,
        )
        _capture(app, 1_000_000, 0)
        assert app._history is not None
        assert app._history.held() > 0
        await app._dispatch_reactor_event(SessionStarted("s"))
        assert app._history.held() == 0
        _capture(app, 1_100_000, 1)
        await app._dispatch_reactor_event(ClientDisconnected(ConnId(7), 0))
        assert app._history.held() == 0

    def test_the_period_is_one_over_fps(self) -> None:
        app = HistoryPolicy()
        app._on_loop_ready()
        assert app._history is not None
        assert app._history.length == 3
        assert app._history.period_us == 100_000

    def test_history_above_one_without_fps_fails_at_class_definition(self) -> None:
        with pytest.raises(TypeError, match="declares no fps"):

            class NoFps(ReactorRobotApp):
                media: Cameras
                history = 2

    def test_an_inherited_fps_counts(self) -> None:
        class Paced(ReactorRobotApp):
            media: Cameras
            fps = 15

        class Deep(Paced):
            history = 4

        assert Deep.history == 4

    @pytest.mark.parametrize("value", [0, -1, 2.0, True, "3"])
    def test_a_bad_history_fails_at_class_definition(self, value: object) -> None:
        with pytest.raises(TypeError, match="history must be an int of at least 1"):

            class Bad(HistoryPolicy):
                history = value

    @pytest.mark.parametrize("value", ["zeros", None, 1])
    def test_a_bad_history_fill_fails_at_class_definition(self, value: object) -> None:
        with pytest.raises(TypeError, match="history_fill must be one of"):

            class Bad(HistoryPolicy):
                history_fill = value
