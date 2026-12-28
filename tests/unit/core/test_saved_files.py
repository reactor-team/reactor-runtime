import errno
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from reactor_runtime.core import saved_files
from reactor_runtime.core.saved_files import (
    CopyCancelledError,
    Reaper,
    content_type_of,
    copy_regular_file,
    file_entry,
    is_session_id,
    write_atomically,
)

_SESSION = "7d9f5c1e-0000-4000-8000-000000000042"


@pytest.mark.parametrize(
    "value", ["", "../weights", "/etc", _SESSION.upper(), _SESSION + "\n", _SESSION + "/x"]
)
def test_only_a_lowercase_uuid_is_a_session_id(value: str) -> None:
    assert is_session_id(_SESSION)
    assert not is_session_id(value)


def test_a_file_is_listed_by_its_name_with_its_type_and_size(tmp_path: Path) -> None:
    path = tmp_path / "blob"
    path.write_bytes(b"12345")

    assert file_entry(path, "clip.mp4") == {
        "name": "clip.mp4",
        "content_type": "video/mp4",
        "size": 5,
    }
    assert content_type_of("no-extension") == "application/octet-stream"


def test_an_atomic_write_replaces_the_file_and_leaves_nothing_else(tmp_path: Path) -> None:
    path = tmp_path / "index.json"
    path.write_bytes(b"old")

    write_atomically(path, b"new")

    assert path.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("failing", ["write", "replace"])
def test_an_atomic_write_that_fails_leaves_the_folder_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    path = tmp_path / "index.json"
    path.write_bytes(b"old")
    write = Path.write_bytes

    def fail(*_: Any) -> None:
        raise OSError(errno.ENOSPC, "no space left on device")

    def write_half(self: Path, data: bytes) -> int:
        write(self, data[:1])
        raise OSError(errno.ENOSPC, "no space left on device")

    with monkeypatch.context() as patch:
        if failing == "write":
            patch.setattr(Path, "write_bytes", write_half)
        else:
            patch.setattr(saved_files.os, "replace", fail)
        with pytest.raises(OSError, match="no space left"):
            write_atomically(path, b"new")

    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


def test_a_copy_refuses_what_is_not_a_regular_file(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"data")
    link = tmp_path / "link"
    link.symlink_to(source)

    assert copy_regular_file(source, tmp_path / "copy") == 4
    assert (tmp_path / "copy").read_bytes() == b"data"
    with pytest.raises(OSError) as refused:  # noqa: PT011
        copy_regular_file(link, tmp_path / "other")
    assert refused.value.errno == errno.ELOOP
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(ValueError, match="not a regular file"):
        copy_regular_file(tmp_path / "pipe", tmp_path / "other")


class _BetweenChunks(threading.Event):
    """An event a copy asks at every chunk, which runs a function when it does."""

    def __init__(self, act: Callable[[], None], *, cancel: bool) -> None:
        super().__init__()
        self._act = act
        self._cancel = cancel
        self.asked = 0

    def is_set(self) -> bool:
        self.asked += 1
        self._act()
        return self._cancel


def test_a_copy_refuses_a_file_that_changes_under_it(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"data")

    def append() -> None:
        with source.open("ab") as writer:
            writer.write(b" and more")
        changing._act = lambda: None

    changing = _BetweenChunks(append, cancel=False)
    with pytest.raises(ValueError, match="changed while it was copied"):
        copy_regular_file(source, tmp_path / "copy", changing)


def test_a_cancelled_copy_stops_at_the_next_chunk(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(bytes(10 * 64 * 1024))
    cancelled = _BetweenChunks(lambda: None, cancel=True)

    with pytest.raises(CopyCancelledError):
        copy_regular_file(source, tmp_path / "copy", cancelled)

    assert cancelled.asked == 1


def test_a_reaper_keeps_sweeping_after_a_sweep_that_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(saved_files, "_REAP_INTERVAL_SECONDS", 0.001)
    swept = threading.Event()
    calls: list[float] = []

    def sweep(now: float) -> None:
        calls.append(now)
        if len(calls) == 1:
            raise OSError("disk went away")
        swept.set()

    reaper = Reaper("test-reaper", sweep)
    reaper.start()
    reaper.start()
    assert swept.wait(timeout=10.0)
    reaper.stop()
    reaper.stop()

    assert not any(thread.name == "test-reaper" for thread in threading.enumerate())


def test_a_reaper_starts_again_after_it_was_stopped() -> None:
    sweeps = threading.Semaphore(0)
    reaper = Reaper("test-reaper", lambda now: sweeps.release())
    for _ in range(2):
        reaper.start()
        assert sweeps.acquire(timeout=10.0)
        reaper.stop()


def test_a_reaper_stopped_in_the_middle_of_a_sweep_does_not_come_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(saved_files, "_STOP_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(saved_files, "_REAP_INTERVAL_SECONDS", 0.001)
    sweeping = threading.Event()
    release = threading.Event()
    sweepers: list[threading.Thread] = []

    def sweep(now: float) -> None:
        sweepers.append(threading.current_thread())
        if len(sweepers) == 1:
            sweeping.set()
            assert release.wait(timeout=10.0)

    reaper = Reaper("test-reaper", sweep)
    reaper.start()
    assert sweeping.wait(timeout=10.0)
    reaper.stop()
    reaper.start()
    release.set()
    sweepers[0].join(timeout=10.0)

    assert not sweepers[0].is_alive()
    reaper.stop()
    assert sweepers.count(sweepers[0]) == 1


def test_a_reaper_started_from_many_threads_runs_once() -> None:
    reaper = Reaper("test-reaper", lambda now: None)
    ready = threading.Barrier(8)

    def start() -> None:
        ready.wait()
        reaper.start()

    starters = [threading.Thread(target=start) for _ in range(8)]
    for starter in starters:
        starter.start()
    for starter in starters:
        starter.join()

    assert [thread.name for thread in threading.enumerate()].count("test-reaper") == 1
    reaper.stop()
