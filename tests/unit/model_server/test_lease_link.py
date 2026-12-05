"""Leased results: the session reads results in place; a span is reused only after its release."""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reactor_runtime.ipc import typed
from reactor_runtime.ipc.lease import ALIGN
from reactor_runtime.model_server import (
    BlockFull,
    ModelServerUnreachable,
    PayloadTooLarge,
    ShmLink,
    UnixShmTransport,
    payload_type,
    shm_link,
)
from reactor_runtime.model_server import codec as codecs
from reactor_runtime.model_server.protocol import Closed, ProtocolError, Reset, Result, Step
from reactor_runtime.model_server.shm_link import Release

LOGGER = "reactor_runtime.model_server.shm_link"


@payload_type
@dataclass(frozen=True)
class Out:
    image: np.ndarray
    extra: np.ndarray | None = None


def _transport(root: Path, codec: str, size: int, frame_limit: int = 1 << 20) -> UnixShmTransport:
    return UnixShmTransport(
        slot_directory=str(root / "s{slot}"),
        session_directory=root / "s0",
        input_bytes=size,
        output_bytes=size,
        codec=codec,
        frame_limit=frame_limit,
    )


class _Server:
    """A model server end that accepts one link and receives on a thread, applying releases."""

    def __init__(self, root: Path, codec: str, size: int, frame_limit: int = 1 << 20) -> None:
        self.address = str(root / "sock")
        self.listener = _transport(root, codec, size, frame_limit).listen(self.address)
        self.received: list[object] = []
        self.raised: list[BaseException] = []
        self._link: ShmLink | None = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    @property
    def link(self) -> ShmLink:
        assert self.ready.wait(5)
        assert self._link is not None
        return self._link

    @property
    def held(self) -> int:
        spans = self.link._spans
        assert spans is not None
        return spans.held

    @property
    def capacity(self) -> int:
        writer = self.link._writer
        assert writer is not None
        return writer.capacity

    def _serve(self) -> None:
        self._link = self.listener.accept()
        self.ready.set()
        try:
            while True:
                self.received.append(self._link.receive())
        except BaseException as exc:
            self.raised.append(exc)

    def close(self) -> None:
        if self._link is not None:
            self._link.close()
        self.listener.close()
        self.thread.join(timeout=5)


def _wait_for(condition: Callable[[], object], seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("the condition did not hold in time")
        gc.collect()
        time.sleep(0.01)


@dataclass
class Pair:
    server: _Server
    session: ShmLink

    def result(self, request_id: int, image: np.ndarray) -> Out:
        """Send a result from the model server and return what the session receives."""
        self.server.link.send(Result(request_id=request_id, output=Out(image)))
        got = self.session.receive()
        assert isinstance(got, Result)
        assert got.request_id == request_id
        return got.output


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "s0").mkdir()
    return tmp_path


def _pair(root: Path, size: int, frame_limit: int = 1 << 20) -> Iterator[Pair]:
    server = _Server(root, "typed-lease", size, frame_limit)
    session = _transport(root, "typed-lease", size, frame_limit).connect(
        server.address, 0, timeout=5
    )
    pair = Pair(server, session)
    try:
        yield pair
    finally:
        session.close()
        server.close()


@pytest.fixture
def pair(root: Path) -> Iterator[Pair]:
    yield from _pair(root, 1 << 20)


@pytest.fixture
def small(root: Path) -> Iterator[Pair]:
    """A link whose output block holds one result of its whole capacity."""
    yield from _pair(root, 1 << 16)


def _full(pair: Pair, value: int = 1) -> np.ndarray:
    return np.full(pair.server.capacity, value, np.uint8)


def test_a_result_arrives_as_read_only_arrays_with_its_values(pair: Pair) -> None:
    image = np.arange(64 * 48 * 3, dtype=np.uint8).reshape(64, 48, 3)
    extra = np.linspace(0, 1, 33, dtype=np.float32)
    pair.server.link.send(Result(request_id=1, output=Out(image, extra)))
    got = pair.session.receive().output
    assert type(got) is Out
    np.testing.assert_array_equal(got.image, image)
    np.testing.assert_array_equal(got.extra, extra)
    for array in (got.image, got.extra, got.image[1:, ::2]):
        assert not array.flags.writeable
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0
    assert pair.server.held == 2


def test_kept_results_stay_unchanged_while_later_results_flow(pair: Pair) -> None:
    kept = [pair.result(i, np.full(1 << 16, i, np.uint8)) for i in range(1, 5)]
    for i in range(5, 60):
        got = pair.result(i, np.full((1 << 16) - i, 255 - i, np.uint8))
        assert int(got.image[0]) == int(got.image[-1]) == 255 - i
        del got
    for i, out in enumerate(kept, start=1):
        assert (out.image == i).all()
    _wait_for(lambda: pair.server.held == 4)


def test_a_dropped_result_frees_its_span_on_the_model_server(pair: Pair) -> None:
    got = pair.result(1, np.ones(1000, np.float32))
    assert pair.server.held == 1
    del got
    _wait_for(lambda: pair.server.held == 0)


def test_results_flow_when_the_block_fits_only_one(small: Pair) -> None:
    for i in range(1, 40):
        got = small.result(i, _full(small, i))
        assert int(got.image[0]) == i
        del got


def test_a_release_reaches_a_writer_that_waits_behind_a_reset(small: Pair) -> None:
    kept = small.result(1, _full(small, 1))
    sent: list[BaseException | None] = []

    def send() -> None:
        try:
            small.server.link.send(Result(request_id=2, output=Out(_full(small, 2))))
            sent.append(None)
        except BaseException as exc:
            sent.append(exc)

    writer = threading.Thread(target=send)
    writer.start()
    time.sleep(0.1)
    small.session.send(Reset(request_id=3, session_id="next"))
    _wait_for(lambda: small.server.received)
    del kept
    writer.join(timeout=5)
    assert sent == [None]
    assert int(small.session.receive().output.image[0]) == 2


def test_a_result_that_finds_no_space_fails_alone_and_the_link_goes_on(
    small: Pair, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(shm_link, "LEASE_WAIT", 0.2)
    kept = small.result(1, _full(small, 1))
    with caplog.at_level(logging.WARNING, logger=LOGGER), pytest.raises(BlockFull) as raised:
        small.server.link.send(Result(request_id=2, output=Out(_full(small, 2))))
    assert "model.resources.sessions.shared_memory.output" in str(raised.value)
    assert any("no free space" in r.getMessage() for r in caplog.records)
    assert small.server.held == 1
    del kept
    assert int(small.result(3, _full(small, 3)).image[0]) == 3


def test_a_result_larger_than_the_block_is_refused_at_once(small: Pair) -> None:
    started = time.monotonic()
    with pytest.raises(PayloadTooLarge):
        small.server.link.send(Result(request_id=1, output=Out(_full(small)[:-1], _full(small))))
    assert time.monotonic() - started < 1
    assert small.server.held == 0


def test_a_result_the_link_cannot_send_gives_its_spans_back(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(data: bytes) -> None:
        raise OSError("the socket broke")

    monkeypatch.setattr(pair.server.link._stream, "send_bytes", broken)
    with pytest.raises(OSError, match="broke"):
        pair.server.link.send(Result(request_id=1, output=Out(np.ones(10), np.ones(20))))
    assert pair.server.held == 0


@pytest.mark.parametrize(
    "holds",
    [
        pytest.param((99,), id="unknown"),
        pytest.param((1, 1), id="repeated"),
        pytest.param(("1",), id="not an int"),
        pytest.param((True,), id="a bool"),
        pytest.param([1], id="not a tuple"),
    ],
)
def test_a_release_the_session_cannot_make_breaks_its_link(pair: Pair, holds: Any) -> None:
    kept = pair.result(1, np.ones(10))
    pair.session._stream.send_bytes(codecs.dumps("typed-lease", Release(holds)))
    _wait_for(lambda: pair.server.raised)
    assert [type(exc) for exc in pair.server.raised] == [ProtocolError]
    del kept


def test_the_session_refuses_a_release_from_the_model_server(pair: Pair) -> None:
    pair.server.link._stream.send_bytes(codecs.dumps("typed-lease", Release((1,))))
    with pytest.raises(ProtocolError, match="sent a release"):
        pair.session.receive()


def test_the_model_server_refuses_a_leased_array_in_a_request(pair: Pair) -> None:
    writer = pair.session._writer
    assert writer is not None
    leasing = typed.prepare(Step(request_id=1, timeout=None, payload=Out(np.ones(ALIGN))))
    pair.session._stream.send_bytes(leasing.finish(writer.name, writer.buffer, [(1, 0)]))
    _wait_for(lambda: pair.server.raised)
    assert [type(exc) for exc in pair.server.raised] == [ProtocolError]
    assert "typed-lease" in str(pair.server.raised[0])


@pytest.mark.parametrize(
    "frames",
    [
        pytest.param([(1, 3)], id="unaligned"),
        pytest.param([(1, -1)], id="past the block"),
        pytest.param([(5, 0), (5, ALIGN)], id="a hold id that does not rise"),
    ],
)
def test_the_session_refuses_a_leased_span_it_cannot_trust(
    pair: Pair, frames: list[tuple[int, int]]
) -> None:
    writer = pair.server.link._writer
    assert writer is not None
    # The frames name the real block; the arrays go to a scratch buffer, so an
    # offset can point past the block.
    scratch = memoryview(bytearray(writer.capacity + 2 * ALIGN))
    got = []
    for request_id, (hold, offset) in enumerate(frames, start=1):
        at = writer.capacity if offset < 0 else offset
        leasing = typed.prepare(Result(request_id=request_id, output=Out(np.ones(ALIGN, np.uint8))))
        pair.server.link._stream.send_bytes(leasing.finish(writer.name, scratch, [(hold, at)]))
        if request_id < len(frames):
            got.append(pair.session.receive())
    with pytest.raises(ProtocolError, match="cannot be read"):
        pair.session.receive()


@pytest.mark.parametrize(
    ("session_codec", "server_codec"),
    [
        ("typed-lease", "typed"),
        ("typed", "typed-lease"),
        ("typed-lease", "pickle"),
        ("pickle", "typed-lease"),
    ],
)
def test_ends_in_different_modes_fail_at_connect_naming_the_setting(
    root: Path, session_codec: str, server_codec: str
) -> None:
    server = _Server(root, server_codec, 1 << 16)
    try:
        with pytest.raises(ModelServerUnreachable, match="REACTOR_MODEL_SERVER_CODEC"):
            _transport(root, session_codec, 1 << 16).connect(server.address, 0, timeout=5)
        _wait_for(lambda: server.raised)
        assert [type(exc) for exc in server.raised] == [ProtocolError]
    finally:
        server.close()


def test_a_result_kept_past_close_stays_readable_and_its_release_is_dropped(
    pair: Pair, caplog: pytest.LogCaptureFixture
) -> None:
    image = np.arange(1 << 14, dtype=np.float32)
    got = pair.result(1, image)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        pair.session.close()
    assert any("holds leased arrays" in r.getMessage() for r in caplog.records)
    pair.server.close()
    np.testing.assert_array_equal(got.image, image)
    del got
    gc.collect()


def test_close_wakes_a_writer_that_waits_for_space(
    small: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shm_link, "LEASE_WAIT", 30.0)
    kept = small.result(1, _full(small, 1))
    raised: list[BaseException] = []

    def send() -> None:
        try:
            small.server.link.send(Result(request_id=2, output=Out(_full(small, 2))))
        except BaseException as exc:
            raised.append(exc)

    writer = threading.Thread(target=send)
    writer.start()
    time.sleep(0.1)
    started = time.monotonic()
    small.server.link.close()
    writer.join(timeout=5)
    assert time.monotonic() - started < 2
    assert [type(exc) for exc in raised] == [Closed]
    del kept


@pytest.fixture
def limited(root: Path) -> Iterator[Pair]:
    """A link whose frames hold at most 1 KiB."""
    yield from _pair(root, 1 << 20, frame_limit=1024)


def test_releases_fit_a_small_frame_limit(limited: Pair) -> None:
    kept = [limited.result(i, np.ones(1, np.uint8)) for i in range(1, 301)]
    assert limited.server.held == 300
    # Hold the session's sends, so all 300 releases wait for one batch.
    with limited.session._stream._send_lock:
        del kept
        gc.collect()
    _wait_for(lambda: limited.server.held == 0)
    assert limited.server.raised == []


def test_a_release_the_session_cannot_send_closes_its_link(
    pair: Pair, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = pair.result(1, np.ones(10))

    def broken(data: bytes) -> None:
        raise OSError("no buffer space")

    monkeypatch.setattr(pair.session._stream, "send_bytes", broken)
    del got
    _wait_for(lambda: pair.session._stream._closed)


def test_a_release_after_close_is_not_queued(pair: Pair) -> None:
    got = pair.result(1, np.ones(10))
    pair.session.close()
    _wait_for(lambda: pair.session._releases.empty())
    del got
    gc.collect()
    assert pair.session._releases.empty()


@dataclass(frozen=True)
class NotRegistered:
    value: int


def test_a_result_with_a_value_the_codec_cannot_carry_holds_no_span(pair: Pair) -> None:
    result = Result(request_id=1, output=(np.ones(1 << 16), NotRegistered(1)))
    with pytest.raises(TypeError, match="payload_type"):
        pair.server.link.send(result)
    assert pair.server.held == 0


def test_a_result_whose_header_passes_the_frame_limit_holds_no_span(limited: Pair) -> None:
    with pytest.raises(PayloadTooLarge, match="frame limit"):
        limited.server.link.send(Result(request_id=1, output=(np.ones(64), "x" * 4096)))
    assert limited.server.held == 0


def test_an_older_model_server_refuses_a_lease_hello_naming_the_setting(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A runtime from before typed-lease has no rr.ShmLeaseHello registered.
    monkeypatch.delitem(typed._BY_NAME, "rr.ShmLeaseHello")
    server = _Server(root, "typed", 1 << 16)
    try:
        with pytest.raises(ModelServerUnreachable, match="REACTOR_MODEL_SERVER_CODEC"):
            _transport(root, "typed-lease", 1 << 16).connect(server.address, 0, timeout=5)
        _wait_for(lambda: server.raised)
        assert [type(exc) for exc in server.raised] == [ProtocolError]
    finally:
        server.close()
