"""The stamp rules of a robot policy's input: unstamped frames, stale stamps and clock jumps.

The synchronizer is driven directly for the stale and jump rules; the app is
driven through its camera reader callback and its ``observe`` command, as the
transport and a robot do.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Actions, Observation, ReactorRobotApp
from reactor_runtime.apps.robot.messages import FramesRefused
from reactor_runtime.apps.robot.sync import CLOCK_JUMP_US, InputSynchronizer
from reactor_runtime.core.model import (
    ClientDisconnected,
    EndReason,
    ReactorEvent,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.events.messages import ModelMessage


def _sync() -> InputSynchronizer:
    return InputSynchronizer(tracks=("scene",), data_tracks=("state",), check_stamps=True)


class TestStaleStamps:
    def test_an_increasing_stamp_is_kept(self) -> None:
        sync = _sync()
        assert sync.push("scene", 1_000, "s1") == "kept"
        assert sync.push("scene", 2_000, "s2") == "kept"
        assert sync.stats().buffered["scene"] == 2

    @pytest.mark.parametrize("stamp", [2_000, 1_999, 1_000])
    def test_a_stamp_not_newer_than_its_track_is_dropped_and_counted(self, stamp: int) -> None:
        sync = _sync()
        sync.push("scene", 2_000, "s2")
        assert sync.push("scene", stamp, "late") == "stale"

        stats = sync.stats()
        assert stats.stale == 1
        assert stats.pushed == 2
        assert stats.buffered["scene"] == 1
        sync.push("state", 2_000, {})
        taken = sync.take()
        assert taken is not None
        assert taken.frames["scene"] == "s2"

    def test_stamps_are_checked_per_track(self) -> None:
        sync = _sync()
        sync.push("scene", 2_000, "s2")
        assert sync.push("state", 1_000, {}) == "kept"
        assert sync.stats().stale == 0

    def test_a_stale_stamp_after_a_take_is_still_stale(self) -> None:
        sync = _sync()
        sync.push("scene", 2_000, "s2")
        sync.push("state", 2_000, {})
        assert sync.take() is not None
        assert sync.push("scene", 2_000, "again") == "stale"

    def test_a_reset_makes_any_stamp_fresh(self) -> None:
        sync = _sync()
        sync.push("scene", 2_000, "s2")
        sync.reset()
        assert sync.push("scene", 1_000, "s1") == "kept"

    def test_without_check_stamps_order_does_not_matter(self) -> None:
        sync = InputSynchronizer(tracks=("scene",))
        sync.push("scene", 2_000, "s2")
        assert sync.push("scene", 1_000, "s1") == "kept"
        assert sync.push("scene", 2_000, "again") == "kept"
        assert sync.push("scene", 2_000 + CLOCK_JUMP_US + 1, "far") == "kept"
        stats = sync.stats()
        assert (stats.stale, stats.jumps, stats.buffered["scene"]) == (0, 0, 3)


class TestClockJumps:
    @pytest.mark.parametrize(
        "jumped",
        [
            pytest.param(50_000_000 - CLOCK_JUMP_US - 1, id="back"),
            pytest.param(50_000_000 + CLOCK_JUMP_US + 1, id="forward"),
        ],
    )
    def test_a_jump_drops_everything_and_keeps_the_new_item(self, jumped: int) -> None:
        sync = _sync()
        sync.push("scene", 49_000_000, "s49")
        sync.push("state", 49_000_000, {"old": True})
        sync.push("scene", 50_000_000, "s50")

        assert sync.push("scene", jumped, "new") == "jump"

        stats = sync.stats()
        assert stats.jumps == 1
        assert stats.resets == 0
        assert stats.stale == 0
        assert dict(stats.buffered) == {"scene": 1, "state": 0}
        assert sync.push("state", jumped, {"new": True}) == "kept"
        taken = sync.take()
        assert taken is not None
        assert taken.capture_time_us == jumped
        assert taken.frames["scene"] == "new"
        assert dict(taken.data["state"]) == {"new": True}

    def test_a_jump_back_forgets_the_last_set_taken(self) -> None:
        sync = _sync()
        sync.push("scene", 50_000_000, "s50")
        sync.push("state", 50_000_000, {})
        assert sync.take() is not None

        sync.push("scene", 1_000, "restarted")
        sync.push("state", 1_000, {})

        taken = sync.take()
        assert taken is not None
        assert taken.capture_time_us == 1_000

    def test_a_jump_is_measured_from_the_newest_stamp_on_any_track(self) -> None:
        sync = _sync()
        sync.push("state", 50_000_000, {})
        # The camera's first frame is far from the state's clock: a jump, though the
        # camera track held nothing yet.
        assert sync.push("scene", 50_000_000 + CLOCK_JUMP_US + 1, "s") == "jump"
        assert sync.stats().buffered["state"] == 0

    @pytest.mark.parametrize("step", [CLOCK_JUMP_US, -CLOCK_JUMP_US])
    def test_a_step_of_exactly_the_limit_is_no_jump(self, step: int) -> None:
        sync = _sync()
        sync.push("state", 50_000_000, {})
        sync.push("scene", 50_000_000, "s")
        pushed = sync.push("scene", 50_000_000 + step, "next")
        assert pushed == ("kept" if step > 0 else "stale")
        assert sync.stats().jumps == 0

    def test_a_small_step_back_is_stale_not_a_jump(self) -> None:
        sync = _sync()
        sync.push("scene", 50_000_000, "s50")
        assert sync.push("scene", 45_000_000, "back") == "stale"
        stats = sync.stats()
        assert (stats.stale, stats.jumps, stats.buffered["scene"]) == (1, 0, 1)


class Cameras(MediaInput):
    scene: Video
    wrist: Video


class StampedPolicy(ReactorRobotApp):
    media: Cameras

    def generate(self, input: Observation, /) -> Actions:
        return Actions([[0.0]], dt_ms=10.0)


class LenientPolicy(StampedPolicy):
    require_stamps = False


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(StampedPolicy)


def _ready(app: StampedPolicy) -> list[ModelMessage]:
    sent: list[ModelMessage] = []
    app._on_loop_ready()
    app.bind_output(
        broadcast=sent.append,
        addressed=lambda *args: None,
        media=lambda chunk: None,
        step=lambda step: None,
    )
    return sent


def _frame(stamp: int | None) -> InputFrame:
    return InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8), capture_time_us=stamp)


def _refused(sent: list[ModelMessage]) -> list[FramesRefused]:
    return [message for message in sent if isinstance(message, FramesRefused)]


class TestUnstampedFrames:
    def test_stamps_are_required_by_default(self) -> None:
        assert StampedPolicy.require_stamps is True

    def test_an_unstamped_frame_is_refused_with_a_message(self) -> None:
        app = StampedPolicy()
        sent = _ready(app)

        app._take_frame("scene", _frame(None), None)

        assert app._unstamped == 1
        assert app._sync.stats().pushed == 0
        refused = _refused(sent)
        assert [message.track for message in refused] == ["scene"]
        assert "capture_time_us" in refused[0].reason
        assert refused[0].to_wire_format()["type"] == "frames_refused"

    def test_the_message_is_sent_once_per_camera_until_a_stamped_frame(self) -> None:
        app = StampedPolicy()
        sent = _ready(app)

        app._take_frame("scene", _frame(None), None)
        app._take_frame("scene", _frame(None), None)
        app._take_frame("wrist", _frame(None), None)
        app._take_frame("scene", _frame(1_000), None)
        app._take_frame("scene", _frame(None), None)
        app._take_frame("wrist", _frame(None), None)

        assert app._unstamped == 5
        assert [message.track for message in _refused(sent)] == ["scene", "wrist", "scene"]

    @pytest.mark.parametrize(
        "boundary",
        [
            SessionStarted("next"),
            SessionEnded("s", EndReason.STOPPED),
            ClientDisconnected(ConnId(1001), 0),
        ],
        ids=["session_started", "session_ended", "last_client_left"],
    )
    async def test_the_message_is_sent_again_after_a_session_boundary(
        self, boundary: ReactorEvent
    ) -> None:
        app = StampedPolicy()
        sent = _ready(app)

        app._take_frame("scene", _frame(None), None)
        await app._dispatch_reactor_event(boundary)
        assert app._refusing == set()
        app._take_frame("scene", _frame(None), None)

        assert [message.track for message in _refused(sent)] == ["scene", "scene"]

    def test_without_require_stamps_an_unstamped_frame_is_stamped_on_arrival(self) -> None:
        app = LenientPolicy()
        sent = _ready(app)

        app._take_frame("scene", _frame(None), None)

        assert app._unstamped == 0
        assert _refused(sent) == []
        assert app._sync.stats().buffered["scene"] == 1

    @pytest.mark.parametrize("value", [1, "yes", None])
    def test_require_stamps_must_be_a_bool(self, value: object) -> None:
        with pytest.raises(TypeError, match="require_stamps"):
            type("Broken", (StampedPolicy,), {"require_stamps": value})


class TestStampRulesInTheApp:
    def test_a_stale_frame_or_state_is_dropped_and_counted(self) -> None:
        app = StampedPolicy()
        _ready(app)

        app._take_frame("scene", _frame(2_000), None)
        app._take_frame("scene", _frame(2_000), None)
        app._observe(capture_time_us=2_000, state={"n": 0})
        app._observe(capture_time_us=1_000, state={"n": -1})

        stats = app._sync.stats()
        assert stats.stale == 2
        assert dict(stats.buffered) == {"scene": 1, "wrist": 0, "state": 1}

    def test_a_stale_state_is_not_kept_for_the_next_session_of_the_loop(self) -> None:
        app = StampedPolicy()
        _ready(app)

        app._observe(capture_time_us=2_000, state={"n": 0})
        app._observe(capture_time_us=1_000, state={"n": -1})

        assert [entry.capture_time_us for entry in app._observed.entries()] == [2_000]
        assert app._observed.stats().accepted == 1

    @pytest.mark.parametrize(
        "jumped",
        [
            pytest.param(1_000, id="back"),
            pytest.param(50_000_000 + CLOCK_JUMP_US + 1, id="forward"),
        ],
    )
    def test_a_jump_drops_the_states_of_the_old_clock(self, jumped: int) -> None:
        app = StampedPolicy()
        _ready(app)
        app._observe(capture_time_us=49_000_000, state={"old": 1})
        app._observe(capture_time_us=50_000_000, state={"old": 2})
        app._take_frame("scene", _frame(50_000_000), None)

        app._observe(capture_time_us=jumped, state={"new": True})

        assert app._sync.stats().jumps == 1
        assert [entry.capture_time_us for entry in app._observed.entries()] == [jumped]
        assert dict(app._sync.stats().buffered) == {"scene": 0, "wrist": 0, "state": 1}

    def test_a_camera_jump_drops_the_states_too(self) -> None:
        app = StampedPolicy()
        _ready(app)
        app._observe(capture_time_us=50_000_000, state={"old": 1})

        app._take_frame("scene", _frame(1_000), None)

        assert app._sync.stats().jumps == 1
        assert app._observed.entries() == ()
        assert dict(app._sync.stats().buffered) == {"scene": 1, "wrist": 0, "state": 0}
