import errno
import json
import os
import re
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from reactor_runtime.artifacts import ArtifactStore, SubmittedArtifact
from reactor_runtime.artifacts import store as store_module
from reactor_runtime.core import ArtifactsConfig

_SESSION = "7d9f5c1e-0000-4000-8000-000000000042"


@pytest.fixture
def submitted() -> list[SubmittedArtifact]:
    return []


@pytest.fixture
def make_store(
    tmp_path: Path, submitted: list[SubmittedArtifact]
) -> Iterator[Callable[..., ArtifactStore]]:
    stores: list[ArtifactStore] = []

    def make(**limits: int) -> ArtifactStore:
        store = ArtifactStore(
            ArtifactsConfig(**limits), submitted.append, root=tmp_path / f"root{len(stores)}"
        )
        store.start_session(1, _SESSION)
        stores.append(store)
        return store

    yield make
    for store in stores:
        store.close()


def _files(store: ArtifactStore) -> dict[str, bytes]:
    """Return everything on the store's disk, by path under its root."""
    assert store.root is not None
    return {
        str(path.relative_to(store.root)): path.read_bytes()
        for path in store.root.rglob("*")
        if path.is_file()
    }


def test_a_submitted_artifact_is_one_folder_with_its_files_and_their_record(
    make_store: Callable[..., ArtifactStore], submitted: list[SubmittedArtifact], tmp_path: Path
) -> None:
    source = tmp_path / "tmp-1234"
    source.write_bytes(b"video")
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "clip.mp4", source)
    store.add(key, "meta/notes.txt", b"hi")
    source.write_bytes(b"something else")
    store.submit(key, {"language": "en"})

    files = _files(store)
    record = json.loads(files.pop(f"{key}/artifact.json"))
    assert files == {f"{key}/clip.mp4": b"video", f"{key}/meta/notes.txt": b"hi"}
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z", record.pop("submitted_at"))
    assert record == {
        "path": "clips/7",
        "session_id": _SESSION,
        "size": 7,
        "files": [
            {"name": "clip.mp4", "content_type": "video/mp4", "size": 5},
            {"name": "meta/notes.txt", "content_type": "text/plain", "size": 2},
        ],
        "metadata": {"language": "en"},
    }
    assert submitted == [SubmittedArtifact(_SESSION, "clips/7", ("clip.mp4", "meta/notes.txt"))]


@pytest.mark.parametrize("path", ["clips/7", "clips", "clips/7/a"])
def test_a_path_that_meets_another_artifacts_path_is_refused(
    make_store: Callable[..., ArtifactStore], path: str
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")

    with pytest.raises(FileExistsError, match="collides with artifact 'clips/7'"):
        store.create(1, path)

    store.discard(key)
    store.create(1, path)


@pytest.mark.parametrize("name", ["a/b", "a", "a/b/c"])
def test_a_file_name_that_meets_another_file_is_refused(
    make_store: Callable[..., ArtifactStore], name: str
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "a/b", b"1")

    with pytest.raises(FileExistsError, match="collides with file 'a/b'"):
        store.add(key, name, b"2")


def test_a_moved_file_leaves_its_place(
    make_store: Callable[..., ArtifactStore], tmp_path: Path
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "clip.mp4", source, move=True)

    assert not source.exists()
    assert _files(store) == {f"{key}.open/clip.mp4": b"video"}


def test_a_file_on_another_disk_is_copied_and_then_removed(
    make_store: Callable[..., ArtifactStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "clip.mp4"
    rename = os.rename

    def across_disks(old: Path, new: Path) -> None:
        if old == source:
            raise OSError(errno.EXDEV, "cross-device link")
        rename(old, new)

    monkeypatch.setattr(store_module.os, "rename", across_disks)
    source.write_bytes(b"video")
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "clip.mp4", source, move=True)

    assert not source.exists()
    assert _files(store) == {f"{key}.open/clip.mp4": b"video"}


@pytest.mark.parametrize("end", ["discard", "close"])
def test_a_file_to_move_stays_in_place_when_the_artifact_is_gone_by_then(
    make_store: Callable[..., ArtifactStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    end: str,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    store = make_store()
    key = store.create(1, "clips/7")
    take_in = store._take_in

    def end_then_take_in(*args: Any) -> bool:
        if end == "discard":
            store.discard(key)
        else:
            store.close(drain_seconds=0)
        return take_in(*args)

    monkeypatch.setattr(store, "_take_in", end_then_take_in)
    with pytest.raises(RuntimeError, match=r"was discarded|shutting down"):
        store.add(key, "clip.mp4", source, move=True)

    assert source.read_bytes() == b"video"
    assert store.root is not None
    assert not store.root.exists() or _files(store) == {}


@pytest.mark.parametrize("change", ["grow", "replace"])
def test_a_file_that_changes_while_it_is_moved_goes_back(
    make_store: Callable[..., ArtifactStore],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    store = make_store(max_disk_bytes=5)
    key = store.create(1, "clips/7")
    rename = os.rename

    def change_then_rename(old: Path, new: Path) -> None:
        if old == source:
            source.unlink()
            if change == "grow":
                source.write_bytes(b"video and more")
            else:
                source.symlink_to(tmp_path)
        rename(old, new)

    with monkeypatch.context() as patch:
        patch.setattr(store_module.os, "rename", change_then_rename)
        with pytest.raises(ValueError, match="changed while it was moved"):
            store.add(key, "meta/clip.mp4", source, move=True)

    assert source.is_symlink() or source.read_bytes() == b"video and more"
    # Neither its name, its folder nor its room stays taken.
    store.add(key, "meta", b"12345")


def test_a_cancelled_move_leaves_the_file_in_place(
    make_store: Callable[..., ArtifactStore], tmp_path: Path
) -> None:
    source = tmp_path / "clip.mp4"
    source.write_bytes(b"video")
    cancelled = threading.Event()
    cancelled.set()
    store = make_store()
    store.add(store.create(1, "clips/7"), "clip.mp4", source, move=True, cancelled=cancelled)

    assert source.read_bytes() == b"video"
    assert _files(store) == {}


@pytest.mark.parametrize("move", [False, True])
def test_a_source_that_is_not_a_regular_file_is_refused(
    make_store: Callable[..., ArtifactStore], tmp_path: Path, move: bool
) -> None:
    os.mkfifo(tmp_path / "pipe")
    (tmp_path / "link").symlink_to(tmp_path / "pipe")
    # A limit nothing meets: what the source is comes before how large it is.
    store = make_store(max_artifact_bytes=1)
    key = store.create(1, "clips/7")

    for source in (tmp_path / "pipe", tmp_path / "link", tmp_path):
        with pytest.raises(ValueError, match="not a regular file"):
            store.add(key, "file", source, move=move)
    with pytest.raises(FileNotFoundError):
        store.add(key, "file", tmp_path / "missing", move=move)

    assert _files(store) == {}
    store.add(key, "file", b"1")


def test_an_artifact_over_its_size_is_refused_before_anything_is_written(
    make_store: Callable[..., ArtifactStore], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    store = make_store(max_artifact_bytes=10)
    key = store.create(1, "clips/7")
    store.add(key, "a", b"123456")
    (tmp_path / "b").write_bytes(b"12345")

    with monkeypatch.context() as patch:
        patch.setattr(store_module, "copy_regular_file", lambda *_: pytest.fail("copied"))
        with pytest.raises(ValueError, match="larger than 10 bytes"):
            store.add(key, "b", tmp_path / "b")

    store.add(key, "b", b"1234")


def test_the_disk_limit_covers_every_artifact_and_is_given_back(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store(max_disk_bytes=10)
    submitted = store.create(1, "a")
    store.add(submitted, "file", b"123456")
    store.submit(submitted, {})
    other = store.create(1, "b")

    with pytest.raises(OSError, match="more than 10 bytes") as full:
        store.add(other, "file", b"12345")
    assert full.value.errno == errno.ENOSPC

    store.add(other, "file", b"1234")
    store.discard(other)
    third = store.create(1, "c")
    store.add(third, "file", b"1234")


def test_a_failed_copy_gives_its_room_back(
    make_store: Callable[..., ArtifactStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "source").write_bytes(b"1234567890")
    store = make_store(max_artifact_bytes=10)
    key = store.create(1, "clips/7")

    def full(source: Path, destination: Path, cancelled: threading.Event) -> int:
        destination.write_bytes(b"123")
        raise OSError(errno.ENOSPC, "no space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(store_module, "copy_regular_file", full)
        with pytest.raises(OSError, match="no space left"):
            store.add(key, "file", tmp_path / "source")
    assert _files(store) == {}

    store.add(key, "file", tmp_path / "source")


def test_a_session_has_only_as_many_artifacts_as_it_may(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store(max_artifacts_per_session=2)
    first = store.create(1, "a")
    store.create(1, "b")
    with pytest.raises(ValueError, match="already has 2 artifacts"):
        store.create(1, "c")

    store.discard(first)
    store.create(1, "c")


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ([1], TypeError),
        ({"when": object()}, TypeError),
        ({"score": float("nan")}, ValueError),
    ],
)
def test_metadata_json_has_no_form_for_leaves_the_artifact_open(
    make_store: Callable[..., ArtifactStore],
    submitted: list[SubmittedArtifact],
    metadata: Any,
    error: type[Exception],
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")

    with pytest.raises(error):
        store.submit(key, metadata)
    assert submitted == []
    assert _files(store) == {f"{key}.open/a": b"1"}

    store.submit(key, {"score": 1.5, "tags": ["x", None], "nested": {"ok": True}})


def test_an_artifact_without_files_is_refused(make_store: Callable[..., ArtifactStore]) -> None:
    store = make_store()
    key = store.create(1, "clips/7")

    with pytest.raises(ValueError, match="has no files"):
        store.submit(key, {})


def test_a_submit_that_cannot_write_leaves_the_artifact_open(
    make_store: Callable[..., ArtifactStore],
    submitted: list[SubmittedArtifact],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")

    def full(*_: Any) -> None:
        raise OSError(errno.ENOSPC, "no space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(store_module, "_write_record", full)
        with pytest.raises(OSError, match="no space left"):
            store.submit(key, {})
    assert submitted == []

    store.submit(key, {})
    assert len(submitted) == 1


def test_files_the_model_writes_itself_are_listed_with_the_size_they_end_up_with(
    make_store: Callable[..., ArtifactStore], submitted: list[SubmittedArtifact]
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")
    with store.open_file(key, "logs/steps.jsonl", "wb", {}) as log:
        log.write(b"123")
    left_open = store.open_file(key, "logs/steps.jsonl", "ab", {})
    left_open.write(b"45")
    store.submit(key, {})

    assert left_open.closed
    assert submitted[0].files == ("a", "logs/steps.jsonl")
    record = json.loads(_files(store)[f"{key}/artifact.json"])
    assert record["size"] == 6
    assert record["files"][1]["size"] == 5


def test_a_written_file_and_an_added_one_cannot_share_a_name(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "added", b"1")
    store.open_file(key, "written", "wb", {})

    with pytest.raises(FileExistsError, match="collides with file 'added'"):
        store.open_file(key, "added", "wb", {})
    with pytest.raises(FileExistsError, match="collides with file 'written'"):
        store.add(key, "written", b"1")
    with pytest.raises(FileExistsError, match="collides with file 'written'"):
        store.open_file(key, "written/deeper", "wb", {})


def test_written_files_over_a_limit_stop_the_submit_and_give_their_room_back(
    make_store: Callable[..., ArtifactStore], submitted: list[SubmittedArtifact]
) -> None:
    for limits, error in (
        ({"max_artifact_bytes": 4}, ValueError),
        ({"max_disk_bytes": 4}, OSError),
    ):
        store = make_store(**limits)
        key = store.create(1, "clips/7")
        store.add(key, "a", b"1")
        store.open_file(key, "b", "wb", {}).write(b"12345")
        for _ in range(2):
            with pytest.raises(error):
                store.submit(key, {})

        store.open_file(key, "b", "wb", {}).write(b"123")
        store.submit(key, {})
        assert store._disk_used == 4

    assert len(submitted) == 2


def test_a_file_that_cannot_be_opened_takes_no_name(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    # open() makes this file, and then fails.
    with pytest.raises(LookupError, match="unknown encoding"):
        store.open_file(key, "logs/a", "w", {"encoding": "no-such-encoding"})
    with pytest.raises(OSError, match="too many open files"):
        store.open_file(key, "notes/b", "w", {"opener": _refuse})
    assert _files(store) == {}

    # Neither the names nor their folders stay taken.
    store.add(key, "logs", b"1")
    store.add(key, "notes", b"1")


def _refuse(path: str, flags: int) -> int:
    raise OSError(errno.EMFILE, "too many open files")


def test_a_file_opened_and_closed_at_every_step_is_not_kept(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    for step in range(5):
        with store.open_file(key, "steps.jsonl", "a", {}) as log:
            log.write(f"{step}\n")

    assert len(store._artifacts[key].handles) == 1


@pytest.mark.parametrize("end", ["discard", "end_session", "close", "start_session"])
def test_whatever_ends_an_artifact_waits_for_a_file_being_opened_and_closes_it(
    make_store: Callable[..., ArtifactStore], end: str
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    enders: list[threading.Thread] = []
    ends: dict[str, Callable[[], object]] = {
        "discard": lambda: store.discard(key),
        "end_session": lambda: store.end_session(1),
        "close": store.close,
        "start_session": lambda: store.start_session(2, _SESSION),
    }

    def open_while_it_ends(path: str, flags: int) -> int:
        enders.append(threading.Thread(target=ends[end]))
        enders[0].start()
        # Long enough for the other thread to delete the folder, if it could.
        enders[0].join(timeout=0.05)
        return os.open(path, flags, 0o600)

    file = store.open_file(key, "logs/a", "w", {"opener": open_while_it_ends})
    enders[0].join(timeout=10.0)

    assert file.closed
    assert store.root is not None
    assert not store.root.exists() or list(store.root.iterdir()) == []
    with pytest.raises(RuntimeError):
        store.open_file(key, "logs/b", "w", {})


def test_a_discard_says_whether_the_artifact_was_open(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store()
    submitted = store.create(1, "submitted")
    store.add(submitted, "a", b"1")
    store.submit(submitted, {})
    unfinished = store.create(1, "unfinished")

    assert not store.discard(submitted)
    assert store.discard(unfinished)
    assert not store.discard(unfinished)


def test_a_submitted_or_discarded_artifact_takes_no_more_changes(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store()
    done = store.create(1, "a")
    store.add(done, "file", b"1")
    store.submit(done, {})
    dropped = store.create(1, "b")
    store.discard(dropped)

    for key, match in ((done, "already submitted"), (dropped, "was discarded")):
        with pytest.raises(RuntimeError, match=match):
            store.add(key, "more", b"2")
        with pytest.raises(RuntimeError, match=match):
            store.open_file(key, "more", "wb", {})
        with pytest.raises(RuntimeError, match=match):
            store.submit(key, {})
        store.discard(key)

    assert set(_files(store)) == {f"{done}/file", f"{done}/artifact.json"}


def test_only_one_of_two_submits_at_once_succeeds(
    make_store: Callable[..., ArtifactStore], submitted: list[SubmittedArtifact]
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")
    start = threading.Barrier(8)
    refused: list[RuntimeError] = []

    def submit() -> None:
        start.wait()
        try:
            store.submit(key, {})
        except RuntimeError as error:
            refused.append(error)

    threads = [threading.Thread(target=submit) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(refused) == 7
    assert len(submitted) == 1


class _SlowCopy:
    """A file copy that stops halfway until the test lets it end."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        copy = store_module.copy_regular_file

        def slow(source: Path, destination: Path, cancelled: threading.Event) -> int:
            self.started.set()
            assert self.release.wait(timeout=10.0)
            return copy(source, destination, cancelled)

        monkeypatch.setattr(store_module, "copy_regular_file", slow)

    def add(self, *args: Any, **kwargs: Any) -> tuple[threading.Thread, list[Exception]]:
        errors: list[Exception] = []

        def run() -> None:
            try:
                args[0].add(*args[1:], **kwargs)
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=run)
        thread.start()
        assert self.started.wait(timeout=10.0)
        return thread, errors


def test_a_file_still_being_added_holds_the_submit_and_its_name(
    make_store: Callable[..., ArtifactStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "source").write_bytes(b"1")
    copy = _SlowCopy(monkeypatch)
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "ready", b"1")
    adding, errors = copy.add(store, key, "slow", tmp_path / "source")

    with pytest.raises(RuntimeError, match="'slow' is still being added"):
        store.submit(key, {})
    with pytest.raises(FileExistsError):
        store.add(key, "slow", b"2")

    copy.release.set()
    adding.join()
    assert errors == []
    store.submit(key, {})


def test_a_cancelled_copy_is_thrown_away_and_does_not_hold_the_submit(
    make_store: Callable[..., ArtifactStore],
    submitted: list[SubmittedArtifact],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "source").write_bytes(b"1")
    copy = _SlowCopy(monkeypatch)
    cancelled = threading.Event()
    store = make_store(max_disk_bytes=2)
    key = store.create(1, "clips/7")
    store.add(key, "ready", b"1")
    adding, _ = copy.add(store, key, "slow", tmp_path / "source", cancelled=cancelled)
    cancelled.set()
    store.submit(key, {})

    copy.release.set()
    adding.join()
    assert submitted[0].files == ("ready",)
    assert set(_files(store)) == {f"{key}/ready", f"{key}/artifact.json"}
    store.add(store.create(1, "b"), "file", b"2")


def test_a_cancelled_copy_gives_its_name_and_its_room_back_at_once(
    make_store: Callable[..., ArtifactStore],
    submitted: list[SubmittedArtifact],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "source").write_bytes(b"12")
    copy = _SlowCopy(monkeypatch)
    cancelled = threading.Event()
    store = make_store(max_artifact_bytes=2, max_disk_bytes=2)
    key = store.create(1, "clips/7")
    adding, errors = copy.add(store, key, "clip", tmp_path / "source", cancelled=cancelled)
    cancelled.set()

    store.add(key, "clip", b"34")
    copy.release.set()
    adding.join()
    store.submit(key, {})

    assert errors == []
    assert _files(store)[f"{key}/clip"] == b"34"


def test_a_discard_during_a_copy_leaves_nothing_behind(
    make_store: Callable[..., ArtifactStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "source").write_bytes(b"12")
    copy = _SlowCopy(monkeypatch)
    store = make_store(max_disk_bytes=2)
    key = store.create(1, "clips/7")
    adding, errors = copy.add(store, key, "slow", tmp_path / "source")
    store.discard(key)
    store.add(store.create(1, "clips/7"), "file", b"12")
    copy.release.set()
    adding.join()

    assert [str(error) for error in errors] == ["artifact 'clips/7' was discarded"]
    assert list(_files(store).values()) == [b"12"]


@pytest.mark.parametrize("end", ["discard", "end_session"])
def test_an_end_during_a_submit_applies_only_when_the_submit_fails(
    make_store: Callable[..., ArtifactStore],
    submitted: list[SubmittedArtifact],
    monkeypatch: pytest.MonkeyPatch,
    end: str,
) -> None:
    store = make_store(max_disk_bytes=2)
    store.start_session(2, _SESSION.replace("42", "43"))
    write = store_module._write_record

    def end_then(session: int, outcome: Callable[..., None]) -> Callable[..., None]:
        def run(folder: Path, record: dict[str, Any]) -> None:
            if end == "discard":
                store.discard(folder.name.removesuffix(".open"))
            else:
                store.end_session(session)
            outcome(folder, record)

        return run

    def fail(*_: Any) -> None:
        raise OSError(errno.EIO, "disk error")

    kept = store.create(1, "kept")
    store.add(kept, "a", b"1")
    monkeypatch.setattr(store_module, "_write_record", end_then(1, write))
    store.submit(kept, {})

    lost = store.create(2, "lost")
    store.add(lost, "a", b"1")
    monkeypatch.setattr(store_module, "_write_record", end_then(2, fail))
    with pytest.raises(OSError, match="disk error"):
        store.submit(lost, {})

    assert [artifact.path for artifact in submitted] == ["kept"]
    assert set(_files(store)) == {f"{kept}/a", f"{kept}/artifact.json"}
    # The room it took is free again.
    store.start_session(3, _SESSION.replace("42", "44"))
    store.add(store.create(3, "lost"), "a", b"1")


def test_a_session_takes_artifacts_until_it_ends_and_not_until_the_next_starts(
    make_store: Callable[..., ArtifactStore], submitted: list[SubmittedArtifact]
) -> None:
    store = make_store()
    store.start_session(2, _SESSION.replace("42", "43"))
    late = store.create(1, "clips/7")
    store.add(late, "a", b"1")
    store.submit(late, {})
    store.create(2, "clips/7")
    store.end_session(1)

    assert [artifact.session_id for artifact in submitted] == [_SESSION]
    for number in (1, 3):
        with pytest.raises(RuntimeError, match="no session is running"):
            store.create(number, "clips/8")
    store.create(2, "clips/8")


def test_the_end_of_a_session_discards_what_it_did_not_submit(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store()
    done = store.create(1, "done")
    store.add(done, "a", b"1")
    store.submit(done, {})
    unfinished = store.create(1, "unfinished")
    store.add(unfinished, "a", b"1")

    store.end_session(1)
    store.end_session(7)

    assert set(_files(store)) == {f"{done}/a", f"{done}/artifact.json"}
    with pytest.raises(RuntimeError, match="was discarded"):
        store.submit(unfinished, {})


def test_a_session_under_a_reused_id_starts_with_every_path_free(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store(max_disk_bytes=1)
    old = store.create(1, "clips/7")
    store.add(old, "a", b"1")
    store.submit(old, {})

    store.start_session(2, _SESSION)

    assert _files(store) == {}
    store.add(store.create(2, "clips/7"), "a", b"2")


def test_a_reused_id_ends_a_submit_of_the_earlier_session(
    make_store: Callable[..., ArtifactStore],
    submitted: list[SubmittedArtifact],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")
    write = store_module._write_record

    def restart_then_write(folder: Path, record: dict[str, Any]) -> None:
        store.start_session(2, _SESSION)
        write(folder, record)

    monkeypatch.setattr(store_module, "_write_record", restart_then_write)
    with pytest.raises(RuntimeError, match="was discarded"):
        store.submit(key, {})

    assert submitted == []
    assert store.root is not None
    assert list(store.root.iterdir()) == []


def test_a_submitted_artifact_ages_out_and_keeps_its_path_taken(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store(max_disk_bytes=1)
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")
    store.submit(key, {})
    submitted_at = store._artifacts[key].submitted_at
    other = store.create(1, "clips/8")

    store._reap_expired(submitted_at + 1799)
    assert _files(store)

    store._reap_expired(submitted_at + 1801)
    assert _files(store) == {}
    with pytest.raises(FileExistsError):
        store.create(1, "clips/7")
    store.add(other, "a", b"1")


def test_an_ended_session_is_forgotten_once_its_artifacts_are_gone(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")
    store.submit(key, {})
    aged_out = store._artifacts[key].submitted_at + 1801

    store.end_session(1)
    store._reap_expired(0.0)
    assert set(store._sessions) == {1}
    store._reap_expired(aged_out)
    assert store._sessions == {}


def test_a_session_that_ends_without_artifacts_is_forgotten_at_once(
    make_store: Callable[..., ArtifactStore], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = make_store()
    store.create(1, "unfinished")
    store.end_session(1)
    assert store._sessions == {}

    store.start_session(2, _SESSION)
    key = store.create(2, "failing")
    store.add(key, "a", b"1")

    def end_then_fail(*_: Any) -> None:
        store.end_session(2)
        assert set(store._sessions) == {2}
        raise OSError(errno.EIO, "disk error")

    monkeypatch.setattr(store_module, "_write_record", end_then_fail)
    with pytest.raises(OSError, match="disk error"):
        store.submit(key, {})
    assert store._sessions == {}


def test_close_lets_a_submit_finish_and_refuses_what_comes_after(
    make_store: Callable[..., ArtifactStore],
    submitted: list[SubmittedArtifact],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")
    late = store.create(1, "clips/8")
    writing = threading.Event()
    release = threading.Event()
    write = store_module._write_record

    def slow(folder: Path, record: dict[str, Any]) -> None:
        writing.set()
        assert release.wait(timeout=10.0)
        write(folder, record)

    monkeypatch.setattr(store_module, "_write_record", slow)
    submitting = threading.Thread(target=store.submit, args=(key, {}))
    submitting.start()
    assert writing.wait(timeout=10.0)
    closing = threading.Thread(target=store.close)
    closing.start()
    while not store._closed:
        pass

    for refused in (lambda: store.create(1, "c"), lambda: store.add(late, "a", b"1")):
        with pytest.raises(RuntimeError, match="shutting down"):
            refused()
    assert submitted == []
    release.set()
    submitting.join()
    closing.join()

    assert len(submitted) == 1
    assert store.root is not None
    assert not store.root.exists()


def test_close_stops_a_copy_and_what_outlives_it_leaves_nothing(
    make_store: Callable[..., ArtifactStore], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"12")
    copy = _SlowCopy(monkeypatch)
    store = make_store()
    key = store.create(1, "clips/7")
    adding, errors = copy.add(store, key, "slow", source)
    store.close(drain_seconds=0.01)
    # As if the copy had made its file while the root was being deleted.
    assert store.root is not None
    store.root.mkdir()
    (store.root / "half.copy").write_bytes(b"1")
    copy.release.set()
    adding.join()

    assert ["shutting down" in str(error) for error in errors] == [True]
    assert not store.root.exists()
    assert source.read_bytes() == b"12"


def test_a_store_that_was_never_used_leaves_no_trace() -> None:
    store = ArtifactStore(ArtifactsConfig(), lambda _: None)
    store.start_session(1, _SESSION)

    assert store.root is None
    store.close()
    store.close()


def test_a_callback_that_fails_does_not_undo_the_submit(tmp_path: Path) -> None:
    def fail(_: SubmittedArtifact) -> None:
        raise RuntimeError("loop is closed")

    store = ArtifactStore(ArtifactsConfig(), fail, root=tmp_path / "root")
    store.start_session(1, _SESSION)
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")
    store.submit(key, {})

    assert f"{key}/artifact.json" in _files(store)
    store.close()


def test_a_session_lists_what_it_submitted_as_the_record_says(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store()
    assert store.submitted(_SESSION) == []
    assert store.submitted("another") is None
    metadata = {"tags": ["x"]}
    for path in ("b", "a"):
        key = store.create(1, path)
        store.add(key, "file", b"1")
        store.submit(key, metadata)
    metadata["tags"].append("changed later")
    store.add(store.create(1, "open"), "file", b"1")

    records = store.submitted(_SESSION)
    assert records is not None
    assert [record["path"] for record in records] == ["b", "a"]
    held = store.hold(_SESSION, "b")
    assert held is not None
    assert json.loads(held.path.read_text()) == records[0]
    assert records[0]["metadata"] == {"tags": ["x"]}


def test_only_what_an_artifact_lists_is_found(make_store: Callable[..., ArtifactStore]) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "meta/info.json", b"{}")
    store.add(store.create(1, "clips/8"), "file", b"1")
    assert store.hold(_SESSION, "clips/7") is None
    store.submit(key, {})

    info = store.hold(_SESSION, "clips/7/meta/info.json")
    assert info is not None
    assert (info.path.read_bytes(), info.content_type) == (b"{}", "application/json")
    for address in (
        "",
        "clips",
        "clips/7/",
        "clips/7/meta",
        "clips/7/artifact.json",
        "clips/7/../../secret",
        "clips/8",
        "clips/8/file",
        "/clips/7",
        "clips/7/" + "a/" * 100_000,
    ):
        assert store.hold(_SESSION, address) is None, address
    assert store.hold("another", "clips/7") is None


def test_the_longest_path_and_file_name_are_found(
    make_store: Callable[..., ArtifactStore],
) -> None:
    longest = "/".join("a" * 8)
    store = make_store()
    key = store.create(1, longest)
    store.add(key, longest, b"1")
    store.submit(key, {})

    held = store.hold(_SESSION, f"{longest}/{longest}")
    assert held is not None
    assert held.path.read_bytes() == b"1"
    assert store.hold(_SESSION, f"{longest}/{longest}/a") is None


@pytest.mark.parametrize("end", ["age_out", "start_session"])
def test_a_file_being_read_stays_on_disk_until_its_last_reader_lets_go(
    make_store: Callable[..., ArtifactStore], end: str
) -> None:
    store = make_store(max_disk_bytes=1)
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")
    store.submit(key, {})
    readers = [store.hold(_SESSION, "clips/7/a") for _ in range(2)]
    if end == "age_out":
        store._reap_expired(store._artifacts[key].submitted_at + 1801)
    else:
        store.start_session(2, _SESSION)

    assert store.hold(_SESSION, "clips/7/a") is None
    for reader in readers:
        assert reader is not None
        assert reader.path.read_bytes() == b"1"
        reader.release()
    assert _files(store) == {}
    # Its bytes were on disk until then, so they counted until then.
    assert store._disk_used == 0


def test_an_aged_out_artifact_is_neither_listed_nor_found(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store()
    key = store.create(1, "clips/7")
    store.add(key, "a", b"1")
    store.submit(key, {})
    store._reap_expired(store._artifacts[key].submitted_at + 1801)

    assert store.submitted(_SESSION) == []
    assert store.hold(_SESSION, "clips/7/a") is None
    store.end_session(1)
    assert store.submitted(_SESSION) is None


def test_a_session_that_saved_nothing_is_unknown_as_soon_as_it_ends(
    make_store: Callable[..., ArtifactStore],
) -> None:
    store = make_store()
    assert store.submitted(_SESSION) == []
    store.end_session(1)
    assert store.submitted(_SESSION) is None
