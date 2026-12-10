"""A stepped session: the step loop runs one step per client request.

Each test drives a small application through ``run()`` and its inbound queue on
the current event loop, with the outbound sinks recording what the runtime
would have sent.
"""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from reactor_runtime import (
    ApplicationError,
    CommandError,
    InputField,
    InputState,
    LocalFile,
    MediaInput,
    Output,
    ReactorApp,
    ReadMode,
    StepCompleted,
    StepOutcome,
    Video,
    event,
)
from reactor_runtime.core.model import (
    ClientConnected,
    ClientDisconnected,
    EndReason,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import (
    CompletedStep,
    ConnId,
    InputFrame,
    StepRefusal,
    StepRefusalKind,
)
from reactor_runtime.interface.internal.input_buffer import InputBuffer
from reactor_runtime.interface.internal.reactor_core import (
    CommandEnvelope,
    PushEnvelope,
    StepEnvelope,
)
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.interface.pipeline.reactor_pipeline import ReactorPipeline

CLIENT = ConnId(1002)


class Frame(Output):
    main_video: Video


class Camera(MediaInput):
    webcam: Video


class State(InputState):
    prompt: str = InputField(default="a forest")


class Stepper(ReactorApp):
    state: State
    camera: Camera

    def __init__(self) -> None:
        super().__init__()
        self.notes: list[str] = []
        self.inputs: list[tuple[str, list[str], int]] = []
        self.emitted = 0

    @event(name="note")
    def note(self, text: str) -> None:
        self.notes.append(text)

    @event(name="reject")
    def reject(self) -> None:
        raise CommandError("rejected", "not this one")

    async def process_input(self) -> tuple[str, list[str], int]:
        if self.state.prompt == "refuse":
            raise ApplicationError("not now")
        frames = webcam(self).try_read(1, mode=ReadMode.FIFO) or []
        return self.state.prompt, list(self.notes), len(frames)

    def generate(self, input: tuple[str, list[str], int]) -> Frame:
        self.inputs.append(input)
        return Frame(main_video=np.zeros((2, 2, 3), dtype=np.uint8))

    async def emit(
        self, output: Output, *, compute_time: float | None = None, drop: bool = False
    ) -> None:
        self.emitted += 1


def webcam(app: Stepper) -> InputBuffer:
    return cast(InputBuffer, app.camera.webcam)


class Failing(Stepper):
    def generate(self, input: Any) -> Frame:
        raise RuntimeError("model blew up")


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(Stepper)


class Harness:
    """An app with its sinks recorded, its inbound queue drained, and its loop running."""

    def __init__(self, app: Stepper) -> None:
        self.app = app
        self.refusals: list[StepRefusal] = []
        self.reports: list[CompletedStep] = []
        self.addressed: list[tuple[Any, ...]] = []
        app._on_loop_ready()
        app.bind_output(
            broadcast=lambda message: None,
            addressed=lambda *args: self.addressed.append(args),
            media=lambda chunk: None,
            step=self.reports.append,
        )
        app._bind_step_refusal(self.refusals.append)
        self.queue: asyncio.Queue[Any] = asyncio.Queue()
        app._inbound_q = self.queue
        self.tasks: list[asyncio.Task[None]] = []

    async def start(self, *, stepped: bool = True) -> None:
        self.tasks = [
            asyncio.create_task(self.app._inbound_loop()),
            asyncio.create_task(self.app.run()),
        ]
        self.post(SessionStarted("s", stepped=stepped))
        self.post(ClientConnected(CLIENT, 1))
        await self.settle()

    def post(self, item: Any) -> None:
        self.queue.put_nowait(item)

    def command(self, name: str, **args: Any) -> None:
        self.post(CommandEnvelope(self._validate(name, args), CLIENT, None))

    def step(
        self,
        request_id: str,
        *commands: tuple[str, dict[str, Any]],
        frames: int = 0,
    ) -> None:
        # The runtime posts a request's commands ahead of it, as a client's own.
        for name, args in commands:
            self.command(name, **args)
        media_input = {
            "webcam": tuple(
                functools.partial(InputFrame, data=np.full((2, 2, 3), i, dtype=np.uint8))
                for i in range(frames)
            )
        }
        self.post(
            StepEnvelope(
                media_input=media_input if frames else {},
                conn_id=CLIENT,
                request_id=request_id,
            )
        )

    def push(self, *values: int) -> None:
        """Push one webcam frame per value, each filled with it, outside any step."""
        self.post(
            PushEnvelope(
                media_input={
                    "webcam": tuple(
                        functools.partial(InputFrame, data=np.full((2, 2, 3), v, dtype=np.uint8))
                        for v in values
                    )
                },
                conn_id=CLIENT,
            )
        )

    def _validate(self, name: str, args: dict[str, Any]) -> Any:
        return ModelContract.of(type(self.app)).validate(name, args)

    async def settle(self) -> None:
        for _ in range(20):
            await asyncio.sleep(0.005)
            if self.queue.empty() and self.app._pending_step is None:
                return

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)


@pytest.fixture
async def harness() -> Any:
    h = Harness(Stepper())
    try:
        yield h
    finally:
        await h.stop()


async def test_a_stepped_session_runs_no_step_until_one_is_requested(harness: Harness) -> None:
    await harness.start()
    await asyncio.sleep(0.02)
    assert harness.app.connected.is_set()
    assert not harness.app._live.is_set()
    assert harness.app.inputs == []


async def test_a_requested_step_writes_its_frames_then_runs_once_after_its_commands(
    harness: Harness,
) -> None:
    await harness.start()
    harness.step("r1", ("set_prompt", {"prompt": "a lake"}), ("note", {"text": "x"}), frames=1)
    await harness.settle()

    assert harness.app.inputs == [("a lake", ["x"], 1)]
    assert harness.refusals == []
    assert len(harness.reports) == 1
    report = harness.reports[0]
    assert report.request is not None
    assert (report.request.request_id, report.request.index) == ("r1", 1)
    assert report.bundle is not None
    assert harness.app.emitted == 0


async def test_steps_are_numbered_from_one_and_a_refused_step_takes_no_number(
    harness: Harness,
) -> None:
    await harness.start()
    harness.step("r1")
    harness.step("r2", ("set_prompt", {"prompt": "refuse"}))
    harness.step("r3", ("set_prompt", {"prompt": "a lake"}))
    await harness.settle()

    assert harness.refusals == [StepRefusal(CLIENT, "r2", 1, "not now")]
    assert [(r.request.request_id, r.request.index) for r in harness.reports if r.request] == [
        ("r1", 1),
        ("r3", 2),
    ]


async def test_a_step_process_input_refuses_leaves_the_state_and_frames_it_was_given(
    harness: Harness,
) -> None:
    await harness.start()
    harness.step("r1", ("set_prompt", {"prompt": "refuse"}), frames=2)
    await harness.settle()

    assert harness.refusals[0].reason == "not now"
    assert harness.app.state.prompt == "refuse"
    assert webcam(harness.app).available == 2
    assert harness.reports == []
    assert harness.app.inputs == []


async def test_a_failing_command_is_answered_alone_and_the_step_still_runs(
    harness: Harness,
) -> None:
    await harness.start()
    harness.step(
        "r1",
        ("set_prompt", {"prompt": "a lake"}),
        ("reject", {}),
        ("note", {"text": "after"}),
        frames=1,
    )
    await harness.settle()

    assert harness.refusals == []
    [(conn_id, failure, request_id)] = harness.addressed
    assert (conn_id, failure.code, request_id) == (CLIENT, "rejected", None)
    assert harness.app.inputs == [("a lake", ["after"], 1)]


async def test_an_empty_request_runs_a_step_on_the_current_state(harness: Harness) -> None:
    await harness.start()
    harness.command("set_prompt", prompt="a lake")
    harness.step("r1")
    await harness.settle()

    assert harness.app.inputs == [("a lake", [], 0)]
    assert [r.request.index for r in harness.reports if r.request] == [1]


async def test_a_step_runs_after_the_commands_sent_before_it_and_before_those_after(
    harness: Harness,
) -> None:
    await harness.start()
    harness.command("note", text="before")
    harness.step("r1")
    harness.command("note", text="after")
    await harness.settle()

    assert harness.app.inputs == [("a forest", ["before"], 0)]
    assert harness.app.notes == ["before", "after"]


async def test_frames_follow_the_models_read_mode_across_steps(harness: Harness) -> None:
    # The model reads one frame FIFO per step, so the second frame of the first
    # request is still buffered for the next step.
    await harness.start()
    harness.step("r1", frames=2)
    harness.step("r2")
    await harness.settle()

    assert [frames for _, _, frames in harness.app.inputs] == [1, 1]
    assert webcam(harness.app).available == 0


async def test_a_step_requested_in_a_session_that_does_not_step_is_refused(
    harness: Harness,
) -> None:
    await harness.start(stepped=False)
    harness.step("r1")
    await harness.settle()

    assert harness.refusals == [StepRefusal(CLIENT, "r1", 1, "the session is not stepped")]
    assert [r for r in harness.reports if r.request is not None] == []


async def test_a_step_requested_with_no_session_running_is_not_ready(harness: Harness) -> None:
    harness.tasks = [
        asyncio.create_task(harness.app._inbound_loop()),
        asyncio.create_task(harness.app.run()),
    ]
    harness.step("r1")
    await harness.settle()

    assert harness.refusals == [
        StepRefusal(CLIENT, "r1", 0, "no session is running", StepRefusalKind.NOT_READY)
    ]
    assert harness.reports == []


async def test_the_end_of_a_stepped_session_empties_the_input_tracks(harness: Harness) -> None:
    await harness.start()
    harness.step("r1", frames=3)
    await harness.settle()
    assert webcam(harness.app).available == 2

    harness.post(SessionEnded("s", EndReason.STOPPED))
    await harness.settle()
    assert webcam(harness.app).available == 0
    assert not harness.app._stepped


async def test_a_model_failure_in_a_requested_step_ends_the_loop() -> None:
    h = Harness(Failing())
    await h.start()
    h.step("r1")
    await asyncio.sleep(0.05)
    run = h.tasks[1]
    assert run.done()
    with pytest.raises(RuntimeError, match="model blew up"):
        run.result()
    assert h.refusals == []
    assert h.reports == []
    await h.stop()


class OwnStreamedLoop(Stepper):
    """Replaces the streamed half of the loop and keeps the step on request."""

    # Only a class inside the runtime package may override _run_streamed.
    __module__ = "reactor_runtime.tests"

    def __init__(self) -> None:
        super().__init__()
        self.streamed_turns = 0
        self.finish_turn = asyncio.Event()

    async def _run_streamed(self) -> None:
        self.streamed_turns += 1
        await self.finish_turn.wait()
        self.finish_turn.clear()


async def test_a_loop_that_replaces_only_its_streamed_half_still_serves_stepped_sessions() -> None:
    h = Harness(OwnStreamedLoop())
    try:
        await h.start()
        h.step("r1", ("set_prompt", {"prompt": "a lake"}))
        await h.settle()
    finally:
        await h.stop()

    app = cast(OwnStreamedLoop, h.app)
    assert app.inputs == [("a lake", [], 0)]
    assert [r.request.request_id for r in h.reports if r.request] == ["r1"]
    assert app.streamed_turns == 0


async def test_a_streamed_session_runs_the_replacement_each_time_the_gate_opens() -> None:
    app = OwnStreamedLoop()
    h = Harness(app)
    try:
        await h.start(stepped=False)
        h.post(ClientDisconnected(CLIENT, 0))
        await h.settle()
        app.finish_turn.set()
        await h.settle()
        assert app.streamed_turns == 1
        h.post(ClientConnected(CLIENT, 1))
        await h.settle()
    finally:
        await h.stop()

    assert app.streamed_turns == 2
    assert app.inputs == []


async def test_the_input_buffers_reset_when_a_replacement_streamed_loop_returns() -> None:
    app = OwnStreamedLoop()
    h = Harness(app)
    try:
        await h.start(stepped=False)
        frame = InputFrame(data=np.zeros((2, 2, 3), dtype=np.uint8))
        webcam(app).push(frame, CLIENT, app._sessions_started)
        assert webcam(app).available == 1
        h.post(ClientDisconnected(CLIENT, 0))
        await h.settle()
        app.finish_turn.set()
        await h.settle()
    finally:
        await h.stop()

    # The replacement never touches the buffers; run() resets them for it.
    assert app.streamed_turns == 1
    assert webcam(app).available == 0


def test_a_model_runs_a_step_on_request_unless_it_replaces_run_or_submit_command() -> None:
    class OwnLoop(Stepper):
        async def run(self) -> None:
            await asyncio.sleep(0)

    class Pipeline(ReactorPipeline):
        state: State

        def inference(self) -> Any:
            yield None

    class OwnCommands(Stepper):
        def submit_command(self, command: Any, conn_id: Any, request_id: Any) -> None:
            super().submit_command(command, conn_id, request_id)

    assert Stepper.supports_stepped()
    assert OwnStreamedLoop.supports_stepped()
    assert not OwnLoop.supports_stepped()
    assert not Pipeline.supports_stepped()
    assert not OwnCommands.supports_stepped()


async def test_a_requested_step_whose_local_file_cannot_be_taken_over_fails_alone(
    tmp_path: Path,
) -> None:
    class LosesItsClip(Stepper):
        async def process_output(self, outcome: StepOutcome) -> StepCompleted:
            if self.state.prompt == "lose it":
                return StepCompleted(files={"output.mp4": LocalFile(tmp_path / "gone.mp4")})
            return StepCompleted(output=outcome.to_output())

    harness = Harness(LosesItsClip())
    try:
        await harness.start()
        harness.step("r1", ("set_prompt", {"prompt": "lose it"}))
        harness.step("r2", ("set_prompt", {"prompt": "a lake"}))
        await harness.settle()
    finally:
        await harness.stop()

    first, second = harness.reports
    assert first.request is not None
    assert first.request.request_id == "r1"
    assert first.error == "a step file could not be handed over: No such file or directory"
    assert first.files == {}
    assert second.request is not None
    assert second.request.request_id == "r2"
    assert second.error is None
    assert second.bundle is not None


# ── pushed frames ──────────────────────────────────────────────────────────────


class Reader(Stepper):
    """Reads every buffered webcam frame in each step, and records its value."""

    def __init__(self) -> None:
        super().__init__()
        self.read: list[list[int]] = []

    async def process_input(self) -> tuple[str, list[str], int]:
        frames = webcam(self).try_read(webcam(self).available, mode=ReadMode.FIFO) or []
        self.read.append([int(frame.data[0, 0, 0]) for frame in frames])
        return self.state.prompt, list(self.notes), len(frames)


@pytest.fixture
async def reader(register_model: Callable[[type], None]) -> Any:
    register_model(Reader)
    h = Harness(Reader())
    try:
        yield h
    finally:
        await h.stop()


def _read(harness: Harness) -> list[list[int]]:
    return cast(Reader, harness.app).read


async def test_frames_pushed_before_a_step_reach_the_model_before_it_and_after_the_one_before(
    reader: Harness,
) -> None:
    await reader.start()
    reader.push(1, 2)
    reader.command("note", text="between")
    reader.step("r1")
    reader.push(3)
    reader.step("r2")
    await reader.settle()

    assert _read(reader) == [[1, 2], [3]]
    assert reader.app.notes == ["between"]
    assert reader.refusals == []


async def test_a_full_buffer_keeps_the_newest_pushed_frames_and_refuses_nothing(
    reader: Harness,
) -> None:
    await reader.start()
    capacity = webcam(reader.app)._maxlen
    reader.push(*range(capacity + 5))
    reader.step("r1")
    await reader.settle()

    assert _read(reader) == [list(range(5, capacity + 5))]
    assert reader.refusals == []


async def test_pushes_queued_one_behind_another_join_and_keep_only_what_the_track_holds(
    reader: Harness,
) -> None:
    app = reader.app
    capacity = webcam(app).frame_bound

    def put(item: Any) -> None:
        app._put(reader.queue, item)

    def push(*values: int) -> PushEnvelope:
        return PushEnvelope(
            media_input={
                "webcam": tuple(
                    functools.partial(InputFrame, data=np.full((2, 2, 3), v, dtype=np.uint8))
                    for v in values
                )
            },
            conn_id=CLIENT,
        )

    put(SessionStarted("s", stepped=True))
    put(ClientConnected(CLIENT, 1))
    put(push(*range(capacity + 3)))
    put(push(capacity + 3, capacity + 4))
    assert app._queued_push is not None
    assert len(app._queued_push[1]["webcam"]) == capacity
    put(StepEnvelope(media_input={}, conn_id=CLIENT, request_id="r1"))
    # Queued behind the step, so it does not join the pushes before it.
    put(push(99))

    assert reader.queue.qsize() == 5
    reader.tasks = [
        asyncio.create_task(app._inbound_loop()),
        asyncio.create_task(app.run()),
    ]
    put(StepEnvelope(media_input={}, conn_id=CLIENT, request_id="r2"))
    await reader.settle()

    assert _read(reader) == [list(range(5, capacity + 5)), [99]]
    assert reader.refusals == []


async def test_pushed_frames_and_a_steps_own_frames_share_the_track_in_order(
    reader: Harness,
) -> None:
    await reader.start()
    reader.push(9)
    # A step's own frames are written when it runs, after the frames pushed
    # before it.
    reader.step("r1", frames=2)
    reader.push(7)
    reader.step("r2")
    await reader.settle()

    assert _read(reader) == [[9, 0, 1], [7]]


@pytest.mark.parametrize("session", ["none", "streamed"])
async def test_frames_pushed_outside_a_stepped_session_are_dropped(
    harness: Harness, session: str
) -> None:
    # Only the inbound queue runs, so nothing but the push could touch the track.
    harness.tasks = [asyncio.create_task(harness.app._inbound_loop())]
    if session == "streamed":
        harness.post(SessionStarted("s", stepped=False))
    harness.push(1)
    await harness.settle()

    assert webcam(harness.app).available == 0
    assert harness.refusals == []


async def test_frames_pushed_in_a_stepped_session_wait_in_the_track_for_a_step(
    harness: Harness,
) -> None:
    harness.tasks = [asyncio.create_task(harness.app._inbound_loop())]
    harness.post(SessionStarted("s", stepped=True))
    harness.push(1, 2)
    await harness.settle()

    assert webcam(harness.app).available == 2
