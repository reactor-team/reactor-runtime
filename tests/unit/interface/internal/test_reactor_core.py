import asyncio
import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from reactor_runtime import (
    Audio,
    MediaInput,
    ModelMessage,
    Output,
    ReactorApp,
    TrackPayload,
    Video,
)
from reactor_runtime.core import Command, MediaChunk, SessionStarted
from reactor_runtime.core.values import ConnId, InputFrame, TrackDirection
from reactor_runtime.interface.internal.reactor_core import (
    CommandEnvelope,
    MediaOps,
    ReactorCore,
    _is_runtime_class,
    _private_names,
)


class Out(Output):
    main: Video


class AvOut(Output):
    main: Video
    speech: Audio


class In(MediaInput):
    camera: Video


class IdleCore(ReactorCore):
    input: In

    async def run(self) -> None:
        await asyncio.sleep(60)


class OutputOnlyCore(ReactorCore):
    async def run(self) -> None:
        await asyncio.sleep(60)


class Go(Command):
    pass


class Ping(ModelMessage):
    note: str


@pytest.fixture(autouse=True)
def _seed_registries(isolate_interface_registries: None, register: Callable[..., None]) -> None:
    register(Out, In)


def frame(value: int = 0) -> InputFrame:
    return InputFrame(data=np.full((2, 2, 3), value, dtype=np.uint8), pts=float(value))


def _capture_media(core: ReactorCore) -> list[MediaChunk]:
    """Bind a media sink that records every emitted chunk."""
    chunks: list[MediaChunk] = []
    core.bind_output(
        broadcast=lambda msg: None,
        addressed=lambda conn, msg, req: None,
        media=chunks.append,
    )
    return chunks


def test_input_buffers_are_wired_from_annotations() -> None:
    core = IdleCore()
    assert set(core._input_buffers) == {"camera"}
    assert vars(core.input)["camera"] is core._input_buffers["camera"]


def test_a_model_without_input_has_no_buffers() -> None:
    core = OutputOnlyCore()
    assert core._input_buffers == {}


def test_to_bundle_converts_a_typed_output() -> None:
    core = OutputOnlyCore()
    data = np.zeros((4, 4, 3), dtype=np.uint8)
    bundle = core._to_bundle(Out(main=data))
    assert set(bundle.tracks) == {"main"}
    assert bundle.tracks["main"].data is data
    assert bundle.tracks["main"].info.direction is TrackDirection.OUT


def test_to_bundle_encodes_a_mapping_as_json() -> None:
    core = OutputOnlyCore()
    data = np.zeros((4, 4, 3), dtype=np.uint8)
    bundle = core._to_bundle(Out(main=TrackPayload(data, metadata={"seed": 7})))
    assert bundle.tracks["main"].data is data
    assert bundle.tracks["main"].metadata == b'{"seed":7}'


def test_to_bundle_passes_author_encoded_bytes_through() -> None:
    core = OutputOnlyCore()
    bundle = core._to_bundle(
        Out(main=TrackPayload(np.zeros((4, 4, 3), dtype=np.uint8), metadata=b"\x00raw"))
    )
    assert bundle.tracks["main"].metadata == b"\x00raw"


def test_to_bundle_encodes_one_entry_per_batched_frame() -> None:
    core = OutputOnlyCore()
    batch = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    bundle = core._to_bundle(Out(main=TrackPayload(batch, metadata=[{"i": 0}, {"i": 1}])))
    assert bundle.tracks["main"].metadata == [b'{"i":0}', b'{"i":1}']


def test_to_bundle_leaves_a_bare_payload_without_metadata() -> None:
    core = OutputOnlyCore()
    bundle = core._to_bundle(Out(main=np.zeros((4, 4, 3), dtype=np.uint8)))
    assert bundle.tracks["main"].metadata is None


def test_to_bundle_rejects_metadata_on_an_audio_track() -> None:
    core = OutputOnlyCore()
    output = AvOut(
        main=np.zeros((4, 4, 3), dtype=np.uint8),
        speech=TrackPayload(np.zeros((1, 480), dtype=np.int16), metadata={"say": "hi"}),
    )
    with pytest.raises(ValueError, match="carries no frame metadata"):
        core._to_bundle(output)


def test_to_bundle_rejects_a_list_of_metadata_for_a_single_frame() -> None:
    core = OutputOnlyCore()
    payload = TrackPayload(np.zeros((4, 4, 3), dtype=np.uint8), metadata=[{"i": 0}, {"i": 1}])
    with pytest.raises(ValueError, match="takes one metadata value"):
        core._to_bundle(Out(main=payload))


def test_to_bundle_rejects_metadata_that_does_not_cover_the_batch() -> None:
    core = OutputOnlyCore()
    payload = TrackPayload(np.zeros((3, 4, 4, 3), dtype=np.uint8), metadata=[{"i": 0}])
    with pytest.raises(ValueError, match="1 metadata entries for 3 frames"):
        core._to_bundle(Out(main=payload))


def test_emit_raises_on_metadata_the_wire_cannot_take() -> None:
    core = OutputOnlyCore()
    _capture_media(core)
    payload = TrackPayload(np.zeros((4, 4, 3), dtype=np.uint8), metadata={"when": object()})
    with pytest.raises(ValueError, match="not JSON-serialisable"):
        asyncio.run(core.emit(Out(main=payload)))


def test_emit_names_the_track_on_metadata_that_refers_to_itself() -> None:
    core = OutputOnlyCore()
    _capture_media(core)
    metadata: dict[str, Any] = {}
    metadata["self"] = metadata
    payload = TrackPayload(np.zeros((4, 4, 3), dtype=np.uint8), metadata=metadata)
    with pytest.raises(ValueError, match="track 'main' metadata is not JSON-serialisable"):
        asyncio.run(core.emit(Out(main=payload)))


def test_emit_tags_the_chunk_with_measured_throughput() -> None:
    core = OutputOnlyCore()
    chunks = _capture_media(core)
    data = np.zeros((4, 4, 3), dtype=np.uint8)
    # One frame in 0.1s is an effective 10 fps.
    asyncio.run(core.emit(Out(main=data), compute_time=0.1))
    assert len(chunks) == 1
    assert chunks[0].fps == 10
    assert chunks[0].n_frames == 1


def test_emit_without_compute_time_uses_the_declared_fps() -> None:
    core = OutputOnlyCore()
    chunks = _capture_media(core)
    asyncio.run(core.emit(Out(main=np.zeros((4, 4, 3), dtype=np.uint8))))
    assert chunks[0].fps == 30


def test_emit_tags_a_batch_with_its_frame_count() -> None:
    core = OutputOnlyCore()
    chunks = _capture_media(core)
    asyncio.run(core.emit(Out(main=np.zeros((4, 8, 8, 3), dtype=np.uint8)), compute_time=0.2))
    # Four frames in 0.2s is 20 fps.
    assert chunks[0].n_frames == 4
    assert chunks[0].fps == 20


def _capture_ops(core: ReactorCore) -> tuple[list[MediaChunk], list[tuple[str, float | int]]]:
    """Bind a media sink and ops that record every emitted chunk and call."""
    chunks: list[MediaChunk] = []
    calls: list[tuple[str, float | int]] = []
    core.bind_output(
        broadcast=lambda msg: None,
        addressed=lambda conn, msg, req: None,
        media=chunks.append,
        media_ops=MediaOps(
            flush=lambda hold: calls.append(("flush", int(hold))),
            set_rate=lambda fps: calls.append(("rate", fps)),
            set_depth=lambda depth: calls.append(("depth", depth)),
        ),
    )
    return chunks, calls


def test_emit_requests_backpressure_by_default() -> None:
    core = OutputOnlyCore()
    chunks = _capture_media(core)
    asyncio.run(core.emit(Out(main=np.zeros((4, 4, 3), dtype=np.uint8))))
    assert chunks[0].wait is True


def test_emit_with_drop_requests_dropping_downstream() -> None:
    core = OutputOnlyCore()
    chunks = _capture_media(core)
    asyncio.run(core.emit(Out(main=np.zeros((4, 4, 3), dtype=np.uint8)), drop=True))
    assert chunks[0].wait is False


def test_emit_is_an_alias_of_the_output_handle() -> None:
    core = OutputOnlyCore()
    chunks = _capture_media(core)
    data = np.zeros((4, 4, 3), dtype=np.uint8)
    asyncio.run(core.emit(Out(main=data), compute_time=0.1))
    asyncio.run(core.output.emit(Out(main=data), compute_time=0.1))
    assert len(chunks) == 2
    assert (chunks[0].fps, chunks[0].n_frames, chunks[0].wait) == (
        chunks[1].fps,
        chunks[1].n_frames,
        chunks[1].wait,
    )


def test_output_fps_reads_the_declared_rate() -> None:
    assert OutputOnlyCore().output.fps == 30.0


def test_assigning_output_fps_repaces_and_retags() -> None:
    core = OutputOnlyCore()
    chunks, calls = _capture_ops(core)
    core.output.fps = 24
    assert ("rate", 24.0) in calls
    asyncio.run(core.emit(Out(main=np.zeros((4, 4, 3), dtype=np.uint8))))
    assert chunks[0].fps == 24


def test_output_fps_rejects_a_non_positive_rate() -> None:
    core = OutputOnlyCore()
    with pytest.raises(ValueError, match="fps must be positive"):
        core.output.fps = 0


def test_fps_assigned_before_bind_is_pushed_at_bind() -> None:
    core = OutputOnlyCore()
    core.output.fps = 24  # as a model would in load(), before binding
    _, calls = _capture_ops(core)
    assert ("rate", 24.0) in calls


def test_buffer_size_is_pushed_at_bind() -> None:
    class Sized(OutputOnlyCore):
        buffer_size = 8

    _, calls = _capture_ops(Sized())
    assert ("depth", 8) in calls


def test_an_undeclared_buffer_size_pushes_no_depth() -> None:
    _, calls = _capture_ops(OutputOnlyCore())
    assert all(name != "depth" for name, _ in calls)


def test_a_non_positive_buffer_size_is_rejected_at_bind() -> None:
    class Zero(OutputOnlyCore):
        buffer_size = 0

    with pytest.raises(ValueError, match="buffer_size must be positive"):
        _capture_ops(Zero())


def test_flush_fans_out_to_the_bound_ops() -> None:
    core = OutputOnlyCore()
    _, calls = _capture_ops(core)
    core.output.flush()
    assert ("flush", 0) in calls


def test_a_hold_flush_reaches_the_bound_ops_as_a_hold() -> None:
    core = OutputOnlyCore()
    _, calls = _capture_ops(core)
    core.output.flush(hold=True)
    assert ("flush", 1) in calls


def test_flush_before_bind_is_a_noop() -> None:
    OutputOnlyCore().output.flush()  # must not raise


def test_push_media_routes_to_the_track_buffer() -> None:
    core = IdleCore()
    core.push_media("camera", frame(1))
    assert core._input_buffers["camera"].available == 1


def test_push_media_for_an_unknown_track_is_a_noop() -> None:
    core = IdleCore()
    assert core.push_media("nope", frame(1)) == 0
    assert core._input_buffers["camera"].available == 0


def test_push_media_reports_the_frames_a_full_buffer_evicts() -> None:
    core = IdleCore()
    evicted = [core.push_media("camera", frame(i)) for i in range(130)]

    assert evicted == [0] * 128 + [1, 1]


def test_an_audio_track_with_buffer_seconds_holds_that_much_audio() -> None:
    class AgentAudio(Audio):
        sample_rate = 24_000
        buffer_seconds = 0.05

    class AudioIn(MediaInput):
        agent_audio: AgentAudio

    class AudioCore(ReactorCore):
        input: AudioIn

        async def run(self) -> None:
            await asyncio.sleep(60)

    core = AudioCore()
    # 10 ms frames at 24 kHz: 0.05 s is five of them.
    ten_ms = InputFrame(data=np.zeros((1, 240), dtype=np.int16))
    evicted = [core.push_media("agent_audio", ten_ms) for _ in range(7)]

    assert evicted == [0, 0, 0, 0, 0, 1, 1]
    assert core._input_buffers["agent_audio"].available == 5


def test_run_is_not_implemented_by_the_core() -> None:
    class Bare(ReactorCore):
        pass

    with pytest.raises(NotImplementedError):
        asyncio.run(Bare().run())


def test_run_crash_reaches_the_bound_failure_sink() -> None:
    class CrashCore(OutputOnlyCore):
        async def run(self) -> None:
            raise RuntimeError("boom")

    core = CrashCore()
    failures: list[BaseException] = []
    core.bind_failure(failures.append)
    core.start_thread()
    assert core._thread is not None
    core._thread.join(timeout=2)
    assert not core._thread.is_alive()
    assert [str(failure) for failure in failures] == ["boom"]


def test_cancellation_does_not_reach_the_failure_sink() -> None:
    core = OutputOnlyCore()
    failures: list[BaseException] = []
    core.bind_failure(failures.append)
    core.start_thread()
    time.sleep(0.1)  # let the loop bootstrap before cancelling it
    core.stop()
    assert core._thread is not None
    core._thread.join(timeout=2)
    assert failures == []


def _ended(core: ReactorCore) -> bool:
    assert core._thread is not None
    core._thread.join(timeout=2)
    return not core._thread.is_alive()


def test_crash_from_another_thread_reaches_the_failure_sink_once() -> None:
    core = OutputOnlyCore()
    failures: list[BaseException] = []
    core.bind_failure(failures.append)
    core.start_thread()
    time.sleep(0.1)  # let run() start idling
    lost = RuntimeError("lost the model server")

    threading.Thread(target=core.crash, args=(lost,)).start()
    core.crash(RuntimeError("a second report"))

    assert _ended(core)
    assert len(failures) == 1
    assert failures == [core._crash]


def test_a_crash_before_the_loop_starts_ends_it_as_it_starts() -> None:
    ran: list[bool] = []

    class Watched(OutputOnlyCore):
        async def run(self) -> None:
            ran.append(True)
            await super().run()

    core = Watched()
    failures: list[BaseException] = []
    core.bind_failure(failures.append)
    lost = RuntimeError("lost during load")
    core.crash(lost)
    core.start_thread()

    assert _ended(core)
    assert failures == [lost]
    assert ran == []


def test_a_crash_from_run_that_then_returns_still_reaches_the_failure_sink() -> None:
    lost = RuntimeError("lost")

    class CrashesAndReturns(OutputOnlyCore):
        async def run(self) -> None:
            self.crash(lost)  # on the loop's own thread, with no await after it

    core = CrashesAndReturns()
    failures: list[BaseException] = []
    core.bind_failure(failures.append)
    core.start_thread()

    assert _ended(core)
    assert failures == [lost]


def test_a_crash_from_run_that_then_raises_reports_the_crash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    lost = RuntimeError("lost")

    class CrashesAndRaises(OutputOnlyCore):
        async def run(self) -> None:
            self.crash(lost)
            raise ValueError("raised after the crash")

    core = CrashesAndRaises()
    failures: list[BaseException] = []
    core.bind_failure(failures.append)
    with caplog.at_level(logging.WARNING):
        core.start_thread()
        assert _ended(core)

    assert failures == [lost]
    also = [r for r in caplog.records if "also raised" in r.getMessage()]
    assert len(also) == 1
    assert also[0].exc_info is not None
    assert isinstance(also[0].exc_info[1], ValueError)


def test_a_subclass_cannot_override_crash() -> None:
    with pytest.raises(TypeError, match=r"Shadowing\.crash: crash\(\) is the runtime's"):

        class Shadowing(OutputOnlyCore):
            def crash(self, error: BaseException) -> None:
                pass


def test_a_subclass_cannot_take_crash_from_a_mixin() -> None:
    class Mixin:
        def crash(self, error: BaseException) -> None:
            pass

    with pytest.raises(TypeError, match=r"Mixed\.crash: crash\(\) is the runtime's"):

        class Mixed(Mixin, OutputOnlyCore):
            pass


def test_a_subclass_cannot_define_a_private_method_of_the_runtime() -> None:
    with pytest.raises(TypeError, match=r"Helper\._fail replaces ReactorApp\._fail"):

        class Helper(ReactorApp):
            def _fail(self, envelope: Any, failure: Any) -> None:
                pass


def test_a_subclass_cannot_define_a_private_attribute_of_the_runtime() -> None:
    with pytest.raises(TypeError, match=r"Looped\._loop replaces ReactorCore\._loop"):

        class Looped(OutputOnlyCore):
            _loop = None


def test_a_subclass_cannot_annotate_a_private_attribute_of_the_runtime() -> None:
    with pytest.raises(TypeError, match=r"Threaded\._thread replaces ReactorCore\._thread"):

        class Threaded(OutputOnlyCore):
            _thread: int


def test_a_subclass_cannot_take_a_private_name_from_a_mixin() -> None:
    class Mixin:
        def _reply(self) -> None:
            pass

    with pytest.raises(TypeError, match=r"Mixin\._reply replaces ReactorApp\._reply"):

        class Mixed(Mixin, ReactorApp):
            pass


def test_a_subclass_may_define_private_names_the_runtime_does_not_use() -> None:
    class Own(ReactorApp):
        _render_count = 0

        def _render(self) -> None:
            pass

        def __scratch(self) -> None:
            pass

    assert Own._render_count == 0


def test_a_class_inside_the_runtime_may_override_its_hooks() -> None:
    class RuntimeApp(ReactorApp):
        __module__ = "reactor_runtime.apps.example"

        _queue_depth = 4

        async def _run_streamed(self) -> None:
            pass

    assert RuntimeApp._queue_depth == 4

    with pytest.raises(TypeError, match=r"Author\._queue_depth replaces RuntimeApp\._queue_depth"):

        class Author(RuntimeApp):
            _queue_depth = 8


@pytest.mark.skipif(
    sys.version_info < (3, 14), reason="before 3.14 a class evaluates its annotations when defined"
)
def test_the_check_reads_annotation_names_without_resolving_them() -> None:
    # Defers its annotations, as every class does from 3.14 without a
    # `from __future__ import annotations`: the name is never resolved.
    class Forward(ReactorApp):
        helper: NotDefinedAnywhere  # noqa: F821  # ty: ignore[unresolved-reference]

    assert Forward.__name__ == "Forward"


def test_every_private_attribute_the_runtime_sets_is_declared_on_its_class() -> None:
    class App(ReactorApp):
        pass

    app = App()
    app._on_loop_ready()

    actual = {name for name in vars(app) if name.startswith("_")}
    declared = set().union(
        *(_private_names(base) for base in type(app).__mro__ if _is_runtime_class(base))
    )
    assert actual - declared == set()


class _CrashAfterTheLastRead:
    """The core's crash lock, which calls crash() the moment the lifecycle's last read ends."""

    def __init__(self, core: ReactorCore, error: BaseException) -> None:
        self._lock = threading.Lock()
        self._core = core
        self._error = error
        self.fired = False

    def __enter__(self) -> None:
        self._lock.acquire()

    def __exit__(self, *exc: object) -> None:
        self._lock.release()
        if self._core._crash_closed and not self.fired:
            self.fired = True
            self._core.crash(self._error)


def test_a_crash_right_after_the_lifecycles_last_read_changes_nothing() -> None:
    class Returns(OutputOnlyCore):
        async def run(self) -> None:
            return

    core = Returns()
    failures: list[BaseException] = []
    core.bind_failure(failures.append)
    late = _CrashAfterTheLastRead(core, RuntimeError("too late"))
    core._crash_lock = late  # type: ignore[assignment]  # ty: ignore[invalid-assignment]  # a hook at the boundary
    core.start_thread()

    assert _ended(core)
    assert late.fired
    assert failures == []
    assert core._crash is None


def test_a_crash_after_the_loop_stopped_reports_nothing() -> None:
    core = OutputOnlyCore()
    failures: list[BaseException] = []
    core.bind_failure(failures.append)
    core.start_thread()
    time.sleep(0.1)
    core.stop()
    assert _ended(core)

    core.crash(RuntimeError("too late"))

    assert failures == []


def test_run_crash_without_a_bound_sink_still_ends_the_thread() -> None:
    class CrashCore(OutputOnlyCore):
        async def run(self) -> None:
            raise RuntimeError("boom")

    core = CrashCore()
    core.start_thread()
    assert core._thread is not None
    core._thread.join(timeout=2)
    assert not core._thread.is_alive()


def test_send_routes_to_the_bound_broadcast_sink() -> None:
    core = OutputOnlyCore()
    sent: list[ModelMessage] = []
    core.bind_output(
        broadcast=sent.append, addressed=lambda conn, msg, req: None, media=lambda chunk: None
    )
    asyncio.run(core.send(Ping(note="hi")))
    assert sent == [Ping(note="hi")]


def test_ingress_lands_on_one_queue_in_the_order_it_was_posted() -> None:
    core = IdleCore()
    core.start_thread()
    try:
        time.sleep(0.1)  # let the loop bootstrap its queue
        started = SessionStarted(session_id="s-1")
        core.post_reactor_event(started)
        core.submit_command(Go(), ConnId(1), "req-1")
        time.sleep(0.1)
        queue = core._inbound_q
        assert queue is not None
        assert queue.qsize() == 2
        assert queue.get_nowait() == started
        envelope = queue.get_nowait()
        assert isinstance(envelope, CommandEnvelope)
        assert envelope.request_id == "req-1"
    finally:
        core.stop()
        time.sleep(0.1)
