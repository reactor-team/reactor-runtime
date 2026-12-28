"""A model's artifacts, from its own loop down to a real store."""

import asyncio
import io
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import IO, Any, assert_type, cast

import pytest

from reactor_runtime import (
    Artifact,
    ReactorApp,
    StepOutcome,
    event,
    session_ended,
    session_started,
)
from reactor_runtime.artifacts import ArtifactStore, SubmittedArtifact
from reactor_runtime.artifacts import store as store_module
from reactor_runtime.core import (
    ArtifactsConfig,
    ClientConnected,
    ConnId,
    EndReason,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.interface.internal.bridge import ModelBridge
from reactor_runtime.interface.internal.reactor_core import ArtifactOps
from reactor_runtime.interface.model.contract import ModelContract

_SESSION = "7d9f5c1e-0000-4000-8000-000000000042"

Script = Callable[[], Awaitable[None]]


class ScriptedModel(ReactorApp):
    """A model whose ``run()`` is one function a test hands it, once a session started."""

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.script: Script | None = None
        self.at_end: Script | None = None
        self.outcome: BaseException | None = None
        self.done = threading.Event()

    async def run(self) -> None:
        await self.started.wait()
        assert self.script is not None
        try:
            await self.script()
        except BaseException as error:
            self.outcome = error
        self.done.set()
        await asyncio.sleep(60)

    @session_started
    async def begin(self) -> None:
        self.started.set()

    @session_ended
    async def finish(self) -> None:
        if self.at_end is not None:
            await self.at_end()


def _until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10.0
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.001)


class Runtime:
    """A model on its own thread, bound to a store the test can read."""

    def __init__(self, root: Path) -> None:
        self.submitted: list[SubmittedArtifact] = []
        self.store = ArtifactStore(ArtifactsConfig(), self.submitted.append, root=root)
        self.model = ScriptedModel()
        self.bridge = self.bind(self.model)

    def bind(self, model: ReactorApp) -> ModelBridge:
        """Bind *model* to the store, as the runner does."""
        bridge = ModelBridge(model, ModelContract.of(type(model)))
        bridge.bind_outbound(
            broadcast=lambda _: None,
            addressed=lambda *_: None,
            media=lambda _: None,
            artifacts=ArtifactOps(
                create=self.store.create,
                add=self.store.add,
                open_file=self.store.open_file,
                submit=self.store.submit,
                discard=self.store.discard,
                end_session=self.store.end_session,
            ),
        )
        return bridge

    def run(self, script: Script) -> None:
        """Run *script* on the model's loop in a session, and raise what it raised."""
        self.model.script = script
        self.store.start_session(1, _SESSION)
        self.bridge.start()
        self.bridge.dispatch_reactor_event(SessionStarted(_SESSION))
        assert self.model.done.wait(timeout=10.0)
        if self.model.outcome is not None:
            raise self.model.outcome

    def end(self) -> None:
        """End the session, and wait until the model is done with it."""
        session = self.store._sessions[1]
        self.bridge.dispatch_reactor_event(SessionEnded(_SESSION, EndReason.STOPPED))
        # The step lock is held from the hook to the end of the clean-up after it.
        _until(lambda: session.ended and not self.model._step_lock.locked())

    def files(self) -> dict[str, bytes]:
        """Return the kept files, by name, whichever artifact they are in."""
        assert self.store.root is not None
        return {p.name: p.read_bytes() for p in self.store.root.rglob("*") if p.is_file()}


@pytest.fixture
def runtime(tmp_path: Path) -> Iterator[Runtime]:
    runtime = Runtime(tmp_path / "root")
    yield runtime
    asyncio.run(runtime.bridge.stop())
    runtime.store.close()


def test_a_model_saves_files_and_bytes_under_a_path(runtime: Runtime, tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")

    async def script() -> None:
        art = Artifact.create("clips/7")
        assert art.path == "clips/7"
        await art.add(clip)
        await art.add(str(clip), "copy.mp4", move=True)
        await art.add(b"hi", name="notes.txt")
        await art.submit(metadata={"language": "en"})

    runtime.run(script)

    assert runtime.submitted == [
        SubmittedArtifact(_SESSION, "clips/7", ("clip.mp4", "copy.mp4", "notes.txt"))
    ]
    assert not clip.exists()
    assert b'"metadata": {"language": "en"}' in runtime.files()["artifact.json"]


@pytest.mark.parametrize(
    ("source", "error", "match"),
    [
        (b"hi", ValueError, "needs a name"),
        (7, TypeError, "path or bytes, got int"),
        ("missing.bin", FileNotFoundError, r"missing\.bin"),
    ],
)
def test_a_source_the_artifact_cannot_take_is_refused(
    runtime: Runtime, source: Any, error: type[Exception], match: str
) -> None:
    async def script() -> None:
        await Artifact.create("clips/7").add(source)

    with pytest.raises(error, match=match):
        runtime.run(script)


def test_create_works_in_a_task_and_a_worker_thread_the_model_starts(runtime: Runtime) -> None:
    async def script() -> None:
        async def in_task() -> str:
            return Artifact.create("task").path

        assert await asyncio.create_task(in_task()) == "task"
        assert (await asyncio.to_thread(Artifact.create, "thread")).path == "thread"

    runtime.run(script)


async def test_create_outside_a_model_says_where_it_works() -> None:
    with pytest.raises(RuntimeError, match="call it from the model's hooks"):
        Artifact.create("clips/7")


def test_the_loop_keeps_running_while_a_file_is_copied(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "clip.mp4").write_bytes(b"video")
    copying = threading.Event()
    release = threading.Event()
    copy = store_module.copy_regular_file
    copied_on: list[str] = []

    def slow(source: Path, destination: Path, cancelled: threading.Event) -> int:
        copied_on.append(threading.current_thread().name)
        copying.set()
        assert release.wait(timeout=10.0)
        return copy(source, destination, cancelled)

    monkeypatch.setattr(store_module, "copy_regular_file", slow)

    async def script() -> None:
        art = Artifact.create("clips/7")
        adding = asyncio.create_task(art.add(tmp_path / "clip.mp4"))
        # Only a loop that is free gets past this wait and lets the copy go on.
        assert await asyncio.to_thread(copying.wait, 10.0)
        assert not adding.done()
        release.set()
        await adding
        await art.submit()

    runtime.run(script)

    assert copied_on != ["model"]
    assert runtime.submitted[0].files == ("clip.mp4",)


def test_a_cancelled_add_leaves_nothing_and_can_be_made_again_at_once(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "clip.mp4").write_bytes(b"video")
    release = threading.Event()
    copy = store_module.copy_regular_file

    def slow(source: Path, destination: Path, cancelled: threading.Event) -> int:
        assert release.wait(timeout=10.0)
        return copy(source, destination, cancelled)

    monkeypatch.setattr(store_module, "copy_regular_file", slow)

    async def script() -> None:
        art = Artifact.create("clips/7")
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(art.add(tmp_path / "clip.mp4"), timeout=0.05)
        # The same name again, while the copy that was cancelled is still running.
        await art.add(b"hi", name="clip.mp4")
        release.set()
        await art.submit()

    runtime.run(script)

    assert runtime.submitted[0].files == ("clip.mp4",)
    _until(lambda: set(runtime.files()) == {"artifact.json", "clip.mp4"})
    assert runtime.files()["clip.mp4"] == b"hi"


def test_a_failed_submit_leaves_the_artifact_open_to_correct(runtime: Runtime) -> None:
    async def script() -> None:
        art = Artifact.create("clips/7")
        with pytest.raises(ValueError, match="has no files"):
            await art.submit()
        await art.add(b"hi", name="notes.txt")
        with pytest.raises(TypeError, match="not JSON serializable"):
            await art.submit(metadata={"path": Path("x")})
        await art.submit()
        with pytest.raises(RuntimeError, match="already submitted"):
            await art.submit()

    runtime.run(script)

    assert len(runtime.submitted) == 1


def test_a_discarded_artifact_frees_its_path(runtime: Runtime) -> None:
    async def script() -> None:
        art = Artifact.create("clips/7")
        await art.add(b"hi", name="notes.txt")
        await art.discard()
        await art.discard()
        with pytest.raises(RuntimeError, match="was discarded"):
            await art.add(b"hi", name="more.txt")
        Artifact.create("clips/7")

    runtime.run(script)

    assert runtime.files() == {}


@pytest.mark.parametrize(
    ("mode", "contents"),
    [("w", "hi"), ("wb", b"hi"), ("a", "hi"), ("ab", b"hi"), ("x", "hi"), ("xb", b"hi")],
)
def test_a_model_writes_a_file_with_any_write_mode_of_open(
    runtime: Runtime, mode: str, contents: Any
) -> None:
    async def script() -> None:
        art = Artifact.create("transcripts/3")
        art.open_file("transcript.txt", cast(Any, mode)).write(contents)
        await art.submit()

    runtime.run(script)

    assert runtime.files()["transcript.txt"] == b"hi"


@pytest.mark.parametrize("mode", ["r", "rb", "w+", "r+b", "wt", "", "clip"])
def test_a_mode_that_reads_is_refused(runtime: Runtime, mode: str) -> None:
    async def script() -> None:
        Artifact.create("transcripts/3").open_file("transcript.txt", cast(Any, mode))

    with pytest.raises(ValueError, match="opens in one of"):
        runtime.run(script)


def test_the_mode_says_whether_a_file_takes_text_or_bytes(runtime: Runtime) -> None:
    async def script() -> None:
        art = Artifact.create("transcripts/3")
        # Checked by the type checker; at run time it returns its argument.
        assert_type(art.open_file("text", "w"), IO[str]).write("hi")
        assert_type(art.open_file("bytes", "ab"), IO[bytes]).write(b"hi")
        assert_type(art.open_file("default"), IO[bytes]).write(b"hi")
        await art.submit()

    runtime.run(script)


def test_a_file_is_the_one_open_returns_and_submit_closes_it(runtime: Runtime) -> None:
    async def script() -> None:
        art = Artifact.create("transcripts/3")
        log = art.open_file("log/transcript.txt", "w", encoding="utf-16-le", newline="")
        assert isinstance(log, io.TextIOWrapper)
        log.write("h\n")
        log.close()
        again = art.open_file("log/transcript.txt", "a", encoding="utf-16-le", newline="")
        again.write("i")
        with pytest.raises(FileExistsError):
            art.open_file("log/transcript.txt", "x")
        await art.submit()
        assert again.closed

    runtime.run(script)

    assert runtime.files()["transcript.txt"] == "h\ni".encode("utf-16-le")


def test_a_block_that_ends_without_a_submit_discards_the_artifact(
    runtime: Runtime, caplog: pytest.LogCaptureFixture
) -> None:
    files: list[Any] = []

    async def fail() -> None:
        async with Artifact.create("raised") as art:
            files.append(art.open_file("log.txt", "w"))
            raise ZeroDivisionError

    async def script() -> None:
        with pytest.raises(ZeroDivisionError):
            await fail()
        assert "not submitted" not in caplog.text

        async with Artifact.create("cancelled") as art:
            files.append(art.open_file("log.txt", "w"))
            await art.discard()
        assert "not submitted" not in caplog.text

        async with Artifact.create("forgotten") as art:
            files.append(art.open_file("log.txt", "w"))
        assert "artifact was not submitted, so it was discarded" in caplog.text

        async with Artifact.create("submitted") as art:
            files.append(art.open_file("log.txt", "w"))
            await art.submit()

        for path in ("raised", "cancelled", "forgotten"):
            Artifact.create(path)

    runtime.run(script)

    assert all(file.closed for file in files)
    assert [artifact.path for artifact in runtime.submitted] == ["submitted"]


def test_a_submit_that_fails_in_a_block_discards_the_artifact(runtime: Runtime) -> None:
    async def script() -> None:
        async with Artifact.create("clips/7") as art:
            await art.add(b"hi", name="notes.txt")
            await art.submit(metadata={"score": float("inf")})

    with pytest.raises(ValueError, match="not JSON compliant"):
        runtime.run(script)

    assert runtime.files() == {}


def test_no_file_can_be_opened_while_the_artifact_is_being_submitted(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    writing = threading.Event()
    release = threading.Event()
    write = store_module._write_record

    def slow(folder: Path, record: dict[str, Any]) -> None:
        writing.set()
        assert release.wait(timeout=10.0)
        write(folder, record)

    monkeypatch.setattr(store_module, "_write_record", slow)

    async def script() -> None:
        art = Artifact.create("transcripts/3")
        art.open_file("log.txt", "w").write("done")
        submitting = asyncio.create_task(art.submit())
        assert await asyncio.to_thread(writing.wait, 10.0)
        with pytest.raises(RuntimeError, match="is being submitted"):
            art.open_file("log.txt", "w")
        with pytest.raises(RuntimeError, match="is being submitted"):
            await art.submit()
        release.set()
        await submitting

    runtime.run(script)

    assert runtime.files()["log.txt"] == b"done"


def test_a_file_left_open_is_closed_when_the_session_ends(runtime: Runtime) -> None:
    files: list[Any] = []

    async def script() -> None:
        files.append(Artifact.create("transcripts/3").open_file("log.txt", "w"))

    runtime.run(script)
    assert not files[0].closed
    runtime.end()

    assert files[0].closed
    assert runtime.files() == {}


def test_the_session_end_hook_can_submit_and_what_it_leaves_is_discarded(runtime: Runtime) -> None:
    kept: list[Artifact] = []

    async def script() -> None:
        for path in ("last", "unfinished"):
            art = Artifact.create(path)
            await art.add(b"hi", name=f"{path}.txt")
            kept.append(art)

    async def at_end() -> None:
        # A new session can start before the model is done with this one.
        runtime.store.start_session(2, _SESSION.replace("42", "43"))
        await kept[0].submit()

    runtime.model.at_end = at_end
    runtime.run(script)
    runtime.end()

    assert runtime.submitted == [SubmittedArtifact(_SESSION, "last", ("last.txt",))]
    assert set(runtime.files()) == {"last.txt", "artifact.json"}


def test_a_model_that_goes_on_after_its_session_is_told_so(runtime: Runtime) -> None:
    resume = asyncio.Event()
    late: list[Exception] = []
    finished = threading.Event()

    async def after_the_session(art: Artifact) -> None:
        await resume.wait()
        for attempt in (lambda: Artifact.create("late"), lambda: art.submit()):
            try:
                result = attempt()
                if not isinstance(result, Artifact):
                    await result
            except RuntimeError as error:
                late.append(error)
        finished.set()

    tasks: list[asyncio.Task[None]] = []

    async def script() -> None:
        art = Artifact.create("clips/7")
        await art.add(b"hi", name="notes.txt")
        tasks.append(asyncio.create_task(after_the_session(art)))

    runtime.run(script)
    runtime.end()
    runtime.model._loop.call_soon_threadsafe(resume.set)

    assert finished.wait(timeout=10.0)
    assert [str(error) for error in late] == [
        "no session is running to take artifact 'late'",
        "the artifact was discarded, or has aged out",
    ]
    assert runtime.submitted == []


class LeavingModel(ReactorApp):
    """A model that leaves a task behind, which saves an artifact once a test says so."""

    def __init__(self, leaves_in: str) -> None:
        super().__init__()
        self.leaves_in = leaves_in
        self.starts = 0
        self.resume = asyncio.Event()
        self.left: asyncio.Task[None] | None = None
        self.outcome: list[str] = []
        self.done = threading.Event()

    def _leave(self, place: str) -> None:
        if place == self.leaves_in and self.left is None:
            self.left = asyncio.create_task(self._save_late())

    async def _save_late(self) -> None:
        await self.resume.wait()
        for create in (Artifact.create, lambda path: asyncio.to_thread(Artifact.create, path)):
            try:
                made = create("late")
                if not isinstance(made, Artifact):
                    await made
                self.outcome.append("saved")
            except RuntimeError as error:
                self.outcome.append(str(error))
        self.done.set()

    @session_started
    async def begin(self) -> None:
        self.starts += 1
        self._leave("session_started")

    @event(name="leave")
    async def leave(self) -> None:
        self._leave("command")

    def generate(self, input: Any) -> None:
        return None

    async def process_output(self, outcome: StepOutcome) -> None:
        self._leave("step")


@pytest.mark.parametrize("leaves_in", ["session_started", "command", "step"])
def test_a_task_that_outlives_its_session_cannot_save_into_the_next(
    runtime: Runtime, leaves_in: str
) -> None:
    model = LeavingModel(leaves_in)
    bridge = runtime.bind(model)
    runtime.store.start_session(1, _SESSION)
    bridge.start()
    bridge.dispatch_reactor_event(SessionStarted(_SESSION))
    bridge.dispatch_reactor_event(ClientConnected(ConnId(1), 1))
    asyncio.run(bridge.submit_command("leave", {}, conn_id=ConnId(1), request_id=None))
    _until(lambda: model.left is not None)
    bridge.dispatch_reactor_event(SessionEnded(_SESSION, EndReason.STOPPED))

    runtime.store.start_session(2, _SESSION.replace("42", "43"))
    bridge.dispatch_reactor_event(SessionStarted(_SESSION))
    _until(lambda: model.starts == 2)
    model._loop.call_soon_threadsafe(model.resume.set)

    assert model.done.wait(timeout=10.0)
    assert model.outcome == ["no session is running to take artifact 'late'"] * 2
    asyncio.run(bridge.stop())
