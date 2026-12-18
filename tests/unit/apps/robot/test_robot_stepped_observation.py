"""A ReactorRobotApp builds a stepped step's Observation from its request.

The request carries a frame per camera and its state as an ``observe`` call;
the default ``process_input()`` checks their stamps as the streamed loop does
and hands ``generate()`` the same Observation a streamed capture would make.
Requests go through the app's inbound queue with its loop running, in a
stepped session; the checks alone are driven through ``requested_capture``.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import Episode, Observation, Proprio, ReactorRobotApp, RobotField
from reactor_runtime.apps.robot.app import NO_OBSERVATION
from reactor_runtime.apps.robot.observe import OBSERVE_BUFFER_SIZE, StampedState
from reactor_runtime.apps.robot.roles import OPERATOR, ROBOT
from reactor_runtime.apps.robot.stepped import (
    STATE_TRACK,
    CaptureRefused,
    requested_capture,
)
from reactor_runtime.core.model import ClientConnected, ClientDisconnected, SessionStarted
from reactor_runtime.core.values import CompletedStep, ConnId, InputFrame, StepRefusal
from reactor_runtime.interface.internal.reactor_core import CommandEnvelope, StepEnvelope
from reactor_runtime.interface.model.contract import ModelContract

ARM = ConnId(1001)
VIEWER = ConnId(1002)


class TwoCameras(MediaInput):
    scene: Video
    wrist: Video


class SteppedArm(ReactorRobotApp):
    """Keeps every observation ``generate()`` receives."""

    episodes = "implicit"
    media: TwoCameras

    def __init__(self) -> None:
        super().__init__()
        self.observations: list[Observation] = []

    def generate(self, input: Observation, /) -> None:
        self.observations.append(input)


class StateReference(SteppedArm):
    sync_reference = "state"


class HistoryArm(SteppedArm):
    fps = 10
    history = 2


class WaitingHistoryArm(HistoryArm):
    history_fill = "wait"


class LongHistoryArm(SteppedArm):
    fps = 10
    history = 3


class Joints(Proprio):
    joints: list[float] = RobotField(unit="rad", length=2)


class ProprioArm(SteppedArm):
    proprio: Joints


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    for cls in (
        SteppedArm,
        StateReference,
        HistoryArm,
        WaitingHistoryArm,
        LongHistoryArm,
        ProprioArm,
    ):
        register_model(cls)


def _frame(stamp: int | None, value: int = 0) -> InputFrame:
    return InputFrame(data=np.full((2, 2, 3), value, dtype=np.uint8), capture_time_us=stamp)


class Stepped:
    """An app in a stepped session, with its inbound queue drained and its loop running."""

    def __init__(self, app: SteppedArm) -> None:
        self.app = app
        self.refusals: list[StepRefusal] = []
        self.steps: list[CompletedStep] = []
        app._on_loop_ready()
        app.bind_output(
            broadcast=lambda message: None,
            addressed=lambda conn, message, request: None,
            media=lambda chunk: None,
            step=self.steps.append,
        )
        app._bind_step_refusal(self.refusals.append)
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        app._inbound_q = self.queue
        self.tasks: list[asyncio.Task[None]] = []

    async def start(self) -> None:
        self.tasks = [
            asyncio.create_task(self.app._inbound_loop()),
            asyncio.create_task(self.app.run()),
        ]
        self.queue.put_nowait(SessionStarted("s", stepped=True))
        self.queue.put_nowait(ClientConnected(ARM, 1))
        self._command("join", None, role=ROBOT)
        await self.settle()

    def _command(self, name: str, step: str | None, **data: Any) -> None:
        command = ModelContract.of(type(self.app)).validate(name, data)
        self.queue.put_nowait(CommandEnvelope(command, ARM, None, step_request_id=step))

    def step(
        self,
        request_id: str,
        frames: Mapping[str, InputFrame | list[InputFrame]],
        state_us: int | None = None,
        state: dict[str, Any] | None = None,
    ) -> None:
        # The runtime posts a request's calls ahead of it, as a client's own.
        if state_us is not None:
            self._command(
                "observe", request_id, capture_time_us=state_us, state=state or {"joints": [0.5]}
            )
        media = {
            name: tuple(
                functools.partial(lambda frame: frame, frame)
                for frame in (sent if isinstance(sent, list) else [sent])
            )
            for name, sent in frames.items()
        }
        self.queue.put_nowait(StepEnvelope(media_input=media, conn_id=ARM, request_id=request_id))

    async def settle(self) -> None:
        for _ in range(40):
            await asyncio.sleep(0.005)
            if self.queue.empty() and self.app._pending_step is None:
                return

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


async def _stepped(app: SteppedArm) -> Stepped:
    harness = Stepped(app)
    await harness.start()
    return harness


@pytest.fixture
async def stepped() -> Any:
    harness = await _stepped(SteppedArm())
    yield harness
    await harness.stop()


async def test_a_request_builds_the_observation_from_its_frames_and_state(
    stepped: Stepped,
) -> None:
    stepped.step(
        "r1",
        {"scene": _frame(50_000, 1), "wrist": _frame(53_000, 2)},
        state_us=49_000,
        state={"joints": [1.0, 2.0]},
    )
    await stepped.settle()

    assert stepped.refusals == []
    [obs] = stepped.app.observations
    assert obs.step == 0
    assert obs.capture_time_us == 50_000
    assert set(obs.frames) == {"scene", "wrist"}
    assert int(obs.frames["scene"][0, 0, 0]) == 1
    assert int(obs.frames["wrist"][0, 0, 0]) == 2
    assert dict(obs.state) == {"joints": [1.0, 2.0]}
    assert dict(obs.skew_us) == {"scene": 0, "wrist": 3_000}
    assert obs.repeated == frozenset()
    assert obs.missing == frozenset()
    assert obs.episode == Episode(1)
    assert len(stepped.steps) == 1


async def test_a_request_hands_generate_the_state_as_the_proprio_type() -> None:
    harness = await _stepped(ProprioArm())
    try:
        harness._command("observe", "r1", capture_time_us=50_000, joints=[1.0, 2.0])
        harness.step("r1", {"scene": _frame(50_000), "wrist": _frame(50_000)})
        await harness.settle()

        assert harness.refusals == []
        [obs] = harness.app.observations
        assert obs.proprio == Joints(joints=[1.0, 2.0])
        assert dict(obs.state) == {"joints": [1.0, 2.0]}
    finally:
        await harness.stop()


async def test_a_request_in_an_episode_started_with_a_task_has_that_task(
    stepped: Stepped,
) -> None:
    stepped._command("start_episode", None, task="stack", seed=3)
    stepped.step("r1", {"scene": _frame(50_000), "wrist": _frame(50_000)}, state_us=50_000)
    await stepped.settle()

    [obs] = stepped.app.observations
    assert obs.task == "stack"
    assert obs.episode == Episode(1, task="stack", seed=3)


async def test_a_camera_beyond_the_tolerance_refuses_the_request(stepped: Stepped) -> None:
    stepped.step("r1", {"scene": _frame(50_000), "wrist": _frame(56_000)}, state_us=50_000)
    await stepped.settle()

    [refusal] = stepped.refusals
    assert refusal.request_id == "r1"
    assert "'wrist'" in refusal.reason
    assert "+6.000 ms" in refusal.reason
    assert "sync_tolerance_ms" in refusal.reason
    assert stepped.app.observations == []


async def test_a_state_beyond_the_tolerance_refuses_the_request(stepped: Stepped) -> None:
    stepped.step("r1", {"scene": _frame(50_000), "wrist": _frame(50_000)}, state_us=40_000)
    await stepped.settle()

    [refusal] = stepped.refusals
    assert "robot state" in refusal.reason
    assert "sync_tolerance_ms" in refusal.reason
    assert stepped.app.observations == []


async def test_an_unstamped_frame_refuses_the_request_and_is_counted(stepped: Stepped) -> None:
    stepped.step("r1", {"scene": _frame(50_000), "wrist": _frame(None)}, state_us=50_000)
    await stepped.settle()

    [refusal] = stepped.refusals
    assert "'wrist'" in refusal.reason
    assert "capture_time_us" in refusal.reason
    assert stepped.app.robot_status().unstamped == 1
    assert stepped.app.observations == []


async def test_a_request_with_no_frame_for_a_camera_is_refused_and_keeps_its_frames(
    stepped: Stepped,
) -> None:
    stepped.step("r1", {"scene": _frame(50_000)}, state_us=50_000)
    await stepped.settle()

    [refusal] = stepped.refusals
    assert refusal.reason.startswith(NO_OBSERVATION)
    assert "'wrist'" in refusal.reason
    assert stepped.app._input_buffers["scene"].available == 1

    stepped.step("r2", {"wrist": _frame(51_000)})
    await stepped.settle()

    [obs] = stepped.app.observations
    assert dict(obs.skew_us) == {"scene": 0, "wrist": 1_000}


async def test_a_request_with_no_state_is_refused(stepped: Stepped) -> None:
    stepped.step("r1", {"scene": _frame(50_000), "wrist": _frame(50_000)})
    await stepped.settle()

    [refusal] = stepped.refusals
    assert refusal.reason.startswith(NO_OBSERVATION)
    assert "observe" in refusal.reason
    assert stepped.app.observations == []


async def test_a_request_with_no_state_keeps_its_frames_for_the_next_one(
    stepped: Stepped,
) -> None:
    stepped.step("r1", {"scene": _frame(50_000), "wrist": _frame(51_000)})
    await stepped.settle()

    [refusal] = stepped.refusals
    assert "observe" in refusal.reason
    assert stepped.app._input_buffers["scene"].available == 1
    assert stepped.app._input_buffers["wrist"].available == 1

    stepped.step("r2", {}, state_us=50_000)
    await stepped.settle()

    assert len(stepped.refusals) == 1
    [obs] = stepped.app.observations
    assert obs.capture_time_us == 50_000
    assert dict(obs.skew_us) == {"scene": 0, "wrist": 1_000}


async def test_a_stale_capture_is_refused_and_a_newer_one_runs_the_next_step(
    stepped: Stepped,
) -> None:
    stepped.step("r1", {"scene": _frame(50_000), "wrist": _frame(50_000)}, state_us=50_000)
    stepped.step("r2", {"scene": _frame(50_000), "wrist": _frame(50_000)}, state_us=50_000)
    stepped.step("r3", {"scene": _frame(80_000), "wrist": _frame(80_000)}, state_us=80_000)
    await stepped.settle()

    [refusal] = stepped.refusals
    assert refusal.request_id == "r2"
    assert "stale" in refusal.reason
    assert [(o.step, o.capture_time_us) for o in stepped.app.observations] == [
        (0, 50_000),
        (1, 80_000),
    ]
    assert stepped.app._episodes.steps == 2


async def test_a_stamp_far_back_is_stale_like_any_other(stepped: Stepped) -> None:
    late = 60_000_000
    stepped.step("r1", {"scene": _frame(late), "wrist": _frame(late)}, state_us=late)
    stepped.step("r2", {"scene": _frame(10_000), "wrist": _frame(10_000)}, state_us=10_000)
    await stepped.settle()

    assert [o.capture_time_us for o in stepped.app.observations] == [late]
    [refusal] = stepped.refusals
    assert refusal.request_id == "r2"
    assert "stale" in refusal.reason


async def test_a_robot_that_connects_again_starts_on_its_own_clock(stepped: Stepped) -> None:
    late = 60_000_000
    stepped.queue.put_nowait(ClientConnected(VIEWER, 2))
    command = ModelContract.of(type(stepped.app)).validate("join", {"role": OPERATOR})
    stepped.queue.put_nowait(CommandEnvelope(command, VIEWER, None))
    for n in range(OBSERVE_BUFFER_SIZE):
        stepped._command("observe", None, capture_time_us=late + n, state={"n": n})
    stepped.step("r1", {"scene": _frame(late), "wrist": _frame(late)}, state_us=late)
    await stepped.settle()

    # The robot restarts while the operator stays: its clock is back near zero.
    stepped.queue.put_nowait(ClientDisconnected(ARM, 1))
    stepped.queue.put_nowait(ClientConnected(ARM, 2))
    stepped._command("join", None, role=ROBOT)
    stepped.step("r2", {"scene": _frame(10_000), "wrist": _frame(10_000)}, state_us=10_000)
    await stepped.settle()

    assert stepped.refusals == []
    assert [o.capture_time_us for o in stepped.app.observations] == [late, 10_000]
    assert dict(stepped.app.observations[-1].state) == {"joints": [0.5]}


async def test_a_request_with_no_state_of_its_own_does_not_reuse_an_earlier_steps_state(
    stepped: Stepped,
) -> None:
    stepped.step("r1", {"scene": _frame(50_000), "wrist": _frame(50_000)}, state_us=50_000)
    stepped.step("r2", {"scene": _frame(50_001), "wrist": _frame(50_001)})
    await stepped.settle()

    assert [o.capture_time_us for o in stepped.app.observations] == [50_000]
    [refusal] = stepped.refusals
    assert refusal.request_id == "r2"
    assert stepped.app._observed.entries() == ()


async def test_a_refused_request_keeps_its_state_for_the_next_one(stepped: Stepped) -> None:
    stepped.step("r1", {"scene": _frame(50_000)}, state_us=50_000)
    await stepped.settle()
    stepped.step("r2", {"scene": _frame(50_000), "wrist": _frame(50_000)})
    await stepped.settle()

    assert [o.capture_time_us for o in stepped.app.observations] == [50_000]


async def test_the_state_may_be_the_reference() -> None:
    harness = await _stepped(StateReference())
    try:
        harness.step("r1", {"scene": _frame(50_000), "wrist": _frame(47_000)}, state_us=48_000)
        await harness.settle()
    finally:
        await harness.stop()

    [obs] = harness.app.observations
    assert obs.capture_time_us == 48_000
    assert dict(obs.skew_us) == {"scene": 2_000, "wrist": -1_000}


async def test_history_stacks_the_requests_of_the_session() -> None:
    harness = await _stepped(HistoryArm())
    try:
        harness.step(
            "r1", {"scene": _frame(0, 1), "wrist": _frame(0, 1)}, state_us=0, state={"n": 1}
        )
        harness.step(
            "r2",
            {"scene": _frame(100_000, 2), "wrist": _frame(100_000, 2)},
            state_us=100_000,
            state={"n": 2},
        )
        await harness.settle()
    finally:
        await harness.stop()

    assert harness.refusals == []
    first, second = harness.app.observations
    assert first.frames["scene"].shape == (2, 2, 2, 3)
    assert [int(f[0, 0, 0]) for f in first.frames["scene"]] == [1, 1]
    assert [int(f[0, 0, 0]) for f in second.frames["scene"]] == [1, 2]
    assert dict(second.state) == {"n": [1, 2]}


def _values(window: np.ndarray) -> list[int]:
    return [int(frame[0, 0, 0]) for frame in window]


async def test_every_frame_of_a_request_fills_the_history_window() -> None:
    harness = await _stepped(LongHistoryArm())
    try:
        harness.step(
            "r1",
            {
                "scene": [_frame(0, 1), _frame(100_000, 2), _frame(200_000, 3)],
                "wrist": [_frame(0, 4), _frame(100_000, 5), _frame(200_000, 6)],
            },
            state_us=200_000,
        )
        await harness.settle()
    finally:
        await harness.stop()

    assert harness.refusals == []
    [obs] = harness.app.observations
    assert obs.capture_time_us == 200_000
    assert obs.frames["scene"].shape == (3, 2, 2, 3)
    assert _values(obs.frames["scene"]) == [1, 2, 3]
    assert _values(obs.frames["wrist"]) == [4, 5, 6]
    assert harness.app._input_buffers["scene"].available == 0


async def test_every_state_of_a_request_fills_the_state_window() -> None:
    harness = await _stepped(LongHistoryArm())
    try:
        for n, stamp in enumerate((0, 100_000)):
            harness._command("observe", "r1", capture_time_us=stamp, state={"n": n})
        harness.step(
            "r1",
            {
                "scene": [_frame(0, 1), _frame(100_000, 2), _frame(200_000, 3)],
                "wrist": [_frame(0, 4), _frame(100_000, 5), _frame(200_000, 6)],
            },
            state_us=200_000,
            state={"n": 2},
        )
        await harness.settle()
    finally:
        await harness.stop()

    assert harness.refusals == []
    [obs] = harness.app.observations
    assert _values(obs.frames["scene"]) == [1, 2, 3]
    # Each instant holds its own state, not the newest one repeated.
    assert list(obs.state["n"]) == [0, 1, 2]


async def test_the_frames_of_a_request_join_those_of_the_previous_requests() -> None:
    harness = await _stepped(LongHistoryArm())
    try:
        harness.step("r1", {"scene": _frame(0, 1), "wrist": _frame(0, 1)}, state_us=0)
        harness.step(
            "r2",
            {
                "scene": [_frame(100_000, 2), _frame(200_000, 3)],
                "wrist": [_frame(100_000, 2), _frame(200_000, 3)],
            },
            state_us=200_000,
        )
        await harness.settle()
    finally:
        await harness.stop()

    assert harness.refusals == []
    _, second = harness.app.observations
    assert _values(second.frames["scene"]) == [1, 2, 3]


async def test_an_earlier_frame_with_no_stamp_stays_out_of_the_history_window() -> None:
    harness = await _stepped(LongHistoryArm())
    try:
        harness.step(
            "r1",
            {
                "scene": [_frame(0, 1), _frame(None, 9), _frame(200_000, 3)],
                "wrist": [_frame(0, 1), _frame(100_000, 2), _frame(200_000, 3)],
            },
            state_us=200_000,
        )
        await harness.settle()
    finally:
        await harness.stop()

    assert harness.refusals == []
    assert harness.app.robot_status().unstamped == 0
    [obs] = harness.app.observations
    assert 9 not in _values(obs.frames["scene"])
    assert _values(obs.frames["scene"]) == [1, 1, 3]
    assert _values(obs.frames["wrist"]) == [1, 2, 3]


async def test_with_a_history_of_one_the_newest_frame_of_a_request_is_the_capture(
    stepped: Stepped,
) -> None:
    stepped.step(
        "r1",
        {
            "scene": [_frame(0, 1), _frame(100_000, 2), _frame(200_000, 3)],
            "wrist": [_frame(100_000, 5), _frame(200_000, 6)],
        },
        state_us=200_000,
    )
    await stepped.settle()

    assert stepped.refusals == []
    [obs] = stepped.app.observations
    assert obs.capture_time_us == 200_000
    assert obs.frames["scene"].shape == (2, 2, 3)
    assert int(obs.frames["scene"][0, 0, 0]) == 3
    assert int(obs.frames["wrist"][0, 0, 0]) == 6
    assert stepped.app._input_buffers["scene"].available == 0


async def test_the_observation_equals_the_streamed_one_for_the_same_capture() -> None:
    frames = {"scene": _frame(50_000, 3), "wrist": _frame(52_000, 4)}

    streamed = SteppedArm()
    streamed._on_loop_ready()
    for name, frame in frames.items():
        streamed._take_frame(name, frame, None)
    streamed._observe(capture_time_us=49_000, state={"joints": [0.25]})
    from_sync = await streamed.process_input()

    harness = await _stepped(SteppedArm())
    try:
        harness.step("r1", frames, state_us=49_000, state={"joints": [0.25]})
        await harness.settle()
    finally:
        await harness.stop()
    [from_request] = harness.app.observations

    assert isinstance(from_sync, Observation)
    for field in ("step", "capture_time_us", "task", "repeated", "missing", "episode"):
        assert getattr(from_request, field) == getattr(from_sync, field), field
    assert dict(from_request.state) == dict(from_sync.state)
    assert dict(from_request.skew_us) == dict(from_sync.skew_us)
    assert from_request.frames.keys() == from_sync.frames.keys()
    for name in from_sync.frames:
        np.testing.assert_array_equal(from_request.frames[name], from_sync.frames[name])


class TestRequestedCapture:
    @staticmethod
    def _states(*stamps: int) -> tuple[StampedState, ...]:
        return tuple(StampedState(stamp, {"at": stamp}, 0.0) for stamp in stamps)

    def test_the_nearest_state_joins_and_the_older_wins_a_tie(self) -> None:
        capture = requested_capture(
            {"scene": _frame(10_000)},
            self._states(8_000, 12_000, 30_000),
            reference="scene",
            tolerance_us=5_000,
            require_stamps=True,
            last_us=None,
            now_us=0,
        )
        assert capture.state.capture_time_us == 8_000
        assert capture.skew_us == {"scene": 0, STATE_TRACK: -2_000}

    def test_an_unstamped_frame_is_stamped_now_when_stamps_are_not_required(self) -> None:
        capture = requested_capture(
            {"scene": _frame(None)},
            self._states(1_000_000),
            reference=STATE_TRACK,
            tolerance_us=5_000,
            require_stamps=False,
            last_us=None,
            now_us=1_002_000,
        )
        assert capture.capture_time_us == 1_000_000
        assert capture.skew_us == {"scene": 2_000, STATE_TRACK: 0}

    def test_an_unstamped_frame_names_its_camera(self) -> None:
        with pytest.raises(CaptureRefused) as refused:
            requested_capture(
                {"scene": _frame(None)},
                self._states(0),
                reference="scene",
                tolerance_us=5_000,
                require_stamps=True,
                last_us=None,
                now_us=0,
            )
        assert refused.value.unstamped == "scene"

    def test_zero_tolerance_asks_for_equal_stamps(self) -> None:
        with pytest.raises(CaptureRefused, match="sync_tolerance_ms"):
            requested_capture(
                {"scene": _frame(10_000), "wrist": _frame(10_001)},
                self._states(10_000),
                reference="scene",
                tolerance_us=0,
                require_stamps=True,
                last_us=None,
                now_us=0,
            )

    def test_a_stamp_far_ahead_is_kept(self) -> None:
        capture = requested_capture(
            {"scene": _frame(3_600_000_000)},
            self._states(3_600_000_000),
            reference="scene",
            tolerance_us=0,
            require_stamps=True,
            last_us=1_000,
            now_us=0,
        )
        assert capture.capture_time_us == 3_600_000_000
