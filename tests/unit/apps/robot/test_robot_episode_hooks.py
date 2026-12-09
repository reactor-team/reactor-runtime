"""Episode hooks run at each boundary, and two episodes never share a frame, a state or history.

The hooks are driven as a client drives the life cycle, with ``start_episode``,
``end_episode`` and ``reset`` through the contract, and by connections and the
session ending. Inputs go in as the camera readers and ``observe`` hand them
over, and observations come out of the default ``process_input()``.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, ReactorApp, Video, session_ended
from reactor_runtime.apps.robot import (
    Actions,
    Episode,
    Observation,
    ReactorRobotApp,
    episode_ended,
    episode_started,
)
from reactor_runtime.apps.robot.loop import PolicyPacer
from reactor_runtime.apps.robot.messages import ActionsMessage
from reactor_runtime.apps.robot.roles import OPERATOR, ROBOT
from reactor_runtime.apps.robot.sync import InputSynchronizer
from reactor_runtime.core.model import (
    ClientConnected,
    ClientDisconnected,
    EndReason,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import ConnId, InputFrame
from reactor_runtime.interface.events.errors import ApplicationError
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(2001)
VIEWER = ConnId(2002)


class Cameras(MediaInput):
    scene: Video
    wrist: Video


class HookedPolicy(ReactorRobotApp):
    """Records every boundary it hears, with the episode phase the hook sees."""

    media: Cameras
    sync_tolerance_ms = 0

    def __init__(self) -> None:
        super().__init__()
        self.heard: list[tuple[str, Episode]] = []

    @episode_started
    def begin(self, episode: Episode) -> None:
        self.heard.append(("started", episode))

    @episode_ended
    async def finish(self, episode: Episode) -> None:
        self.heard.append(("ended", episode))

    @session_ended
    def bye(self) -> None:
        self.heard.append(("session_ended", Episode(0)))

    def generate(self, input: Observation, /) -> Actions:
        return Actions([[0.0]], dt_ms=10.0)


class ImplicitHookedPolicy(HookedPolicy):
    episodes = "implicit"


class HistoryPolicy(HookedPolicy):
    fps = 10
    history = 3


class RepeatingPolicy(HookedPolicy):
    sync_deadline_ms = 0
    on_late = "repeat_last"


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (HookedPolicy, ImplicitHookedPolicy, HistoryPolicy, RepeatingPolicy, SlowEndPolicy):
        register_model(cls)


def _ready[T: ReactorApp](app: T) -> T:
    app._on_loop_ready()
    app.bind_output(
        broadcast=lambda message: None,
        addressed=lambda conn, message, request: None,
        media=lambda chunk: None,
        step=lambda step: None,
    )
    return app


async def _live(app: ReactorRobotApp, *conns: ConnId) -> None:
    await app._dispatch_reactor_event(SessionStarted("s"))
    for total, conn in enumerate(conns, start=1):
        await app._dispatch_reactor_event(ClientConnected(conn, total))
    await _send(app, ARM, "join", role=ROBOT)


async def _send(app: ReactorApp, conn: ConnId, name: str, **data: Any) -> None:
    command = ModelContract.of(type(app)).validate(name, data)
    await app._dispatch_command(CommandEnvelope(command, conn, "r"))


def _frame(stamp: int, value: int) -> InputFrame:
    return InputFrame(data=np.full((2, 2, 3), value, dtype=np.uint8), capture_time_us=stamp)


def _capture(app: ReactorRobotApp, stamp: int, value: int, *, wrist: bool = True) -> None:
    # The reference frame goes last, so with a zero deadline the others join it.
    if wrist:
        app._take_frame("wrist", _frame(stamp, value), None)
    app._observe(capture_time_us=stamp, state={"n": value})
    app._take_frame("scene", _frame(stamp, value), None)


async def _observation(app: ReactorRobotApp) -> Observation:
    obs = await app.process_input()
    assert isinstance(obs, Observation)
    return obs


def _values(obs: Observation) -> list[int]:
    return [int(frame[0, 0, 0]) for frame in obs.frames["scene"]]


# -- the decorators ---------------------------------------------------------------


@pytest.mark.parametrize("hook", [episode_started, episode_ended])
def test_a_hook_takes_exactly_episode(hook: Callable[..., Any]) -> None:
    def no_episode(self: object) -> None: ...

    def extra(self: object, episode: Episode, client: object) -> None: ...

    for wrong in (no_episode, extra):
        with pytest.raises(TypeError, match="exactly one parameter named 'episode'"):
            hook(wrong)


def test_a_class_has_one_method_per_episode_hook() -> None:
    with pytest.raises(TypeError, match="one method per episode hook"):

        class Twice(ReactorRobotApp):
            @episode_started
            def first(self, episode: Episode) -> None: ...

            @episode_started
            def second(self, episode: Episode) -> None: ...

    with pytest.raises(TypeError, match="one method per episode hook"):

        class Again(HookedPolicy):
            @episode_started
            def other(self, episode: Episode) -> None: ...


def test_a_subclass_extends_a_hook_by_overriding_it() -> None:
    class Extended(HookedPolicy):
        def begin(self, episode: Episode) -> None:
            super().begin(episode)
            self.heard.append(("extended", episode))

    assert Extended.__robot_episode_hooks__["episode_started"] is Extended.__dict__["begin"]
    assert ReactorRobotApp.__robot_episode_hooks__ == {}


def test_one_method_name_cannot_be_both_hooks_across_a_subclass() -> None:
    class Base(ReactorRobotApp):
        @episode_started
        def hook(self, episode: Episode) -> None: ...

    with pytest.raises(TypeError, match="both @episode_started and @episode_ended"):

        class Swapped(Base):
            @episode_ended
            def hook(self, episode: Episode) -> None: ...


def test_a_subclass_cannot_replace_a_hook_with_a_non_method() -> None:
    with pytest.raises(TypeError, match="not a method"):

        class Replaced(HookedPolicy):
            begin = 3


# -- when the hooks run -----------------------------------------------------------


async def test_start_and_end_episode_run_the_hooks_with_the_episode() -> None:
    app = _ready(HookedPolicy())
    await _live(app, ARM)

    await _send(app, ARM, "start_episode")
    await _send(app, ARM, "end_episode")
    await _send(app, ARM, "start_episode")
    await _send(app, ARM, "reset")
    await _send(app, ARM, "reset")

    assert app.heard == [
        ("started", Episode(1)),
        ("ended", Episode(1, ended_by="end_episode", outcome="aborted")),
        ("started", Episode(2)),
        ("ended", Episode(2, ended_by="reset", outcome="aborted")),
    ]
    assert app.episode_phase() == "idle"


async def test_refused_commands_run_no_hook() -> None:
    app = _ready(HookedPolicy())
    await _live(app, ARM)

    await _send(app, ARM, "end_episode")
    await _send(app, ARM, "start_episode")
    await _send(app, ARM, "start_episode")

    assert app.heard == [("started", Episode(1))]


async def test_the_robot_leaving_runs_episode_ended() -> None:
    app = _ready(HookedPolicy())
    await _live(app, ARM, VIEWER)
    await _send(app, VIEWER, "join", role=OPERATOR)
    await _send(app, ARM, "start_episode")

    await app._dispatch_reactor_event(ClientDisconnected(ARM, 1))

    assert app.heard[-1] == ("ended", Episode(1, ended_by="robot_left", outcome="aborted"))


async def test_the_session_ending_runs_episode_ended_before_session_ended() -> None:
    app = _ready(HookedPolicy())
    await _live(app, ARM)
    await _send(app, ARM, "start_episode")

    await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))

    assert [kind for kind, _ in app.heard] == ["started", "ended", "session_ended"]
    assert app.heard[1] == ("ended", Episode(1, ended_by="session_ended", outcome="aborted"))


class SlowEndPolicy(ImplicitHookedPolicy):
    """Yields in its ``episode_ended`` hook, and counts the actions sent until it returns."""

    def __init__(self) -> None:
        super().__init__()
        self.actions = 0
        self.actions_at_end: int | None = None

    @episode_ended
    async def finish(self, episode: Episode) -> None:
        self.heard.append(("ended", episode))
        self.actions_at_end = self.actions
        for _ in range(5):
            await asyncio.sleep(0.01)


async def test_no_step_runs_after_the_session_ending_ends_the_last_episode() -> None:
    app = SlowEndPolicy()

    def broadcast(message: object) -> None:
        if isinstance(message, ActionsMessage):
            app.actions += 1

    app._on_loop_ready()
    app.bind_output(
        broadcast=broadcast,
        addressed=lambda conn, message, request: None,
        media=lambda chunk: None,
        step=lambda step: None,
    )
    await _live(app, ARM)
    stamp = 1_000

    async def stream() -> None:
        nonlocal stamp
        while True:
            app._input_buffers["wrist"].push(_frame(stamp, 1), ARM, app._sessions_started)
            app._observe(capture_time_us=stamp, state={"n": 1})
            app._input_buffers["scene"].push(_frame(stamp, 1), ARM, app._sessions_started)
            stamp += 10_000
            await asyncio.sleep(0.002)

    loop = asyncio.create_task(app.run())
    robot = asyncio.create_task(stream())
    try:
        deadline = time.monotonic() + 2.0
        while app.actions < 3:
            assert time.monotonic() < deadline, "the policy never stepped"
            await asyncio.sleep(0.005)

        await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))
        await asyncio.sleep(0.05)
    finally:
        robot.cancel()
        loop.cancel()
        await asyncio.gather(robot, loop, return_exceptions=True)

    kinds = [kind for kind, _ in app.heard]
    assert kinds == ["started", "ended", "session_ended"]
    assert app.heard[1] == ("ended", Episode(1, ended_by="session_ended", outcome="aborted"))
    assert app.actions == app.actions_at_end


async def test_a_session_ending_with_no_episode_running_runs_no_episode_hook() -> None:
    app = _ready(HookedPolicy())
    await _live(app, ARM)

    await app._dispatch_reactor_event(SessionEnded("s", EndReason.STOPPED))

    assert [kind for kind, _ in app.heard] == ["session_ended"]


async def test_a_raising_hook_is_logged_and_the_episode_goes_on() -> None:
    class Faulty(HookedPolicy):
        def begin(self, episode: Episode) -> None:
            raise RuntimeError("boom")

    app = _ready(Faulty())
    await _live(app, ARM)

    await _send(app, ARM, "start_episode")

    assert app.episode_phase() == "running"


async def test_implicit_the_first_observation_runs_episode_started_before_generate() -> None:
    app = _ready(ImplicitHookedPolicy())
    await _live(app, ARM)
    _capture(app, 1_000, 1)

    assert await app._policy_step(_pacer())

    assert app.heard == [("started", Episode(1))]
    assert app._policy_steps == 1


def _pacer() -> PolicyPacer:
    return PolicyPacer(None)


# -- two episodes never share an input ------------------------------------------------


async def test_a_new_episode_drops_what_arrived_before_it_started() -> None:
    app = _ready(HookedPolicy())
    await _live(app, ARM)
    _capture(app, 1_000, 1)
    await _send(app, ARM, "start_episode")

    with pytest.raises(ApplicationError, match="no observation"):
        await app.process_input()
    _capture(app, 2_000, 2)
    assert (await _observation(app)).capture_time_us == 2_000


async def test_an_episode_end_drops_what_its_captures_left_behind() -> None:
    app = _ready(HookedPolicy())
    await _live(app, ARM)
    await _send(app, ARM, "start_episode")
    _capture(app, 1_000, 1, wrist=False)

    await _send(app, ARM, "end_episode")
    await _send(app, ARM, "start_episode")
    app._take_frame("wrist", _frame(3_000, 3), None)
    _capture(app, 3_000, 3, wrist=False)

    obs = await _observation(app)
    assert obs.capture_time_us == 3_000
    assert app._sync.stats().buffered == {"scene": 0, "wrist": 0, "state": 0}


async def test_a_capture_of_the_last_episode_arriving_late_never_reaches_the_next() -> None:
    app = _ready(HookedPolicy())
    await _live(app, ARM)
    await _send(app, ARM, "start_episode")
    _capture(app, 1_000, 1)
    _capture(app, 2_000, 2, wrist=False)
    assert (await _observation(app)).capture_time_us == 1_000

    await _send(app, ARM, "end_episode")
    await _send(app, ARM, "start_episode")
    app._take_frame("wrist", _frame(2_000, 2), None)
    _capture(app, 1_500, 9)

    with pytest.raises(ApplicationError, match="no observation"):
        await app.process_input()
    assert app._sync.stats().buffered == {"scene": 0, "wrist": 0, "state": 0}


async def test_the_history_window_of_a_new_episode_holds_none_of_the_last() -> None:
    app = _ready(HistoryPolicy())
    await _live(app, ARM)
    await _send(app, ARM, "start_episode")
    for n in range(3):
        _capture(app, 1_000_000 + n * 100_000, n + 1)
    assert _values(await _observation(app)) == [1, 2, 3]

    await _send(app, ARM, "end_episode")
    await _send(app, ARM, "start_episode")
    _capture(app, 1_300_000, 4)
    first = await _observation(app)
    _capture(app, 1_400_000, 5)
    second = await _observation(app)

    assert _values(first) == [4, 4, 4]
    assert dict(first.state) == {"n": [4, 4, 4]}
    assert _values(second) == [4, 4, 5]


async def test_implicit_the_history_after_an_end_starts_from_the_end() -> None:
    class ImplicitHistory(HistoryPolicy):
        episodes = "implicit"

    app = _ready(ImplicitHistory())
    await _live(app, ARM)
    await _send(app, ARM, "start_episode")
    for n in range(3):
        _capture(app, 1_000_000 + n * 100_000, n + 1)
    await _send(app, ARM, "end_episode")
    _capture(app, 1_300_000, 4)

    assert await app._policy_step(_pacer())
    assert app.heard[-1] == ("started", Episode(2))
    _capture(app, 1_400_000, 5)
    assert _values(await _observation(app)) == [4, 4, 5]


async def test_repeat_last_never_repeats_an_item_of_the_last_episode() -> None:
    app = _ready(RepeatingPolicy())
    await _live(app, ARM)
    await _send(app, ARM, "start_episode")
    _capture(app, 1_000, 1)
    assert (await _observation(app)).capture_time_us == 1_000

    await _send(app, ARM, "end_episode")
    await _send(app, ARM, "start_episode")
    _capture(app, 2_000, 2, wrist=False)

    with pytest.raises(ApplicationError, match="no observation"):
        await app.process_input()
    _capture(app, 3_000, 3)
    assert (await _observation(app)).capture_time_us == 3_000
    _capture(app, 4_000, 4, wrist=False)
    obs = await _observation(app)
    assert obs.capture_time_us == 4_000
    assert obs.repeated == {"wrist"}
    assert int(obs.frames["wrist"][0, 0, 0]) == 3


# -- the synchronizer's cut -------------------------------------------------------------


def test_cut_drops_what_is_held_and_keeps_the_counts() -> None:
    sync = InputSynchronizer(tracks=("scene", "wrist"))
    sync.push("scene", 1_000, "s1")
    sync.push("wrist", 1_000, "w1")

    sync.cut()

    assert sync.take() is None
    stats = sync.stats()
    assert (stats.pushed, stats.cuts, stats.resets) == (2, 1, 0)
    assert stats.buffered == {"scene": 0, "wrist": 0}


def test_after_a_cut_nothing_at_or_before_the_last_set_taken_is_handed_out() -> None:
    sync = InputSynchronizer(tracks=("scene",))
    sync.push("scene", 2_000, "s2")
    assert sync.take() is not None

    sync.cut()
    sync.push("scene", 1_000, "s1")

    assert sync.take() is None


def test_after_a_cut_a_stamp_up_to_the_newest_any_track_saw_is_stale() -> None:
    sync = InputSynchronizer(tracks=("scene", "wrist"), check_stamps=True)
    sync.push("scene", 1_000, "s1")
    sync.push("wrist", 3_000, "w3")

    sync.cut()

    assert sync.push("wrist", 2_000, "w2") == "stale"
    assert sync.push("scene", 3_000, "s3") == "stale", (
        "the scene lagged, but 3000 is before the cut"
    )
    assert sync.push("scene", 3_001, "s4") == "kept"


def test_a_reset_after_a_cut_forgets_its_bound() -> None:
    sync = InputSynchronizer(tracks=("scene",), check_stamps=True)
    sync.push("scene", 60_000_000, "s60")
    sync.cut()
    sync.reset()

    assert sync.push("scene", 1_000, "s1") == "kept"


def test_after_a_cut_repeat_last_has_nothing_to_repeat_until_a_new_set() -> None:
    sync = InputSynchronizer(tracks=("scene", "wrist"), deadline_us=0, on_late="repeat_last")
    sync.push("wrist", 1_000, "w1")
    sync.push("scene", 1_000, "s1")
    assert sync.take() is not None

    sync.cut()
    sync.push("scene", 2_000, "s2")

    assert sync.take() is None
    assert sync.stats().late_dropped == 1
