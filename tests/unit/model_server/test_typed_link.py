"""The typed shared-memory link: payloads cross intact; the model server runs no session code."""

from __future__ import annotations

import pickle
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from reactor_runtime.ipc import typed
from reactor_runtime.model_server import (
    ModelServerUnreachable,
    ShmLink,
    UnixShmTransport,
    payload_type,
)
from reactor_runtime.model_server.link import StreamLink
from reactor_runtime.model_server.protocol import (
    Closed,
    Failed,
    Hello,
    ProtocolError,
    Result,
    Signal,
    Step,
    error_of,
    failure,
)
from reactor_runtime.model_server.shm_link import ShmHello, ShmRefused


@payload_type
@dataclass(frozen=True)
class Tick:
    tick: int
    latent: np.ndarray
    prompt: str | None = None


@payload_type
@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    sizes: tuple[int, int]


@payload_type
@dataclass(frozen=True)
class Stop:
    reason: str


@dataclass(frozen=True)
class NotRegistered:
    value: int


class _Marker:
    """Pickled, it creates a file when it is unpickled."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __reduce__(self) -> tuple[object, tuple[str, str]]:
        return (open, (self.path, "w"))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "s0").mkdir()
    return tmp_path


def _transport(root: Path, codec: str, size: int = 1 << 20) -> UnixShmTransport:
    return UnixShmTransport(
        slot_directory=str(root / "s{slot}"),
        session_directory=root / "s0",
        input_bytes=size,
        output_bytes=size,
        codec=codec,
    )


class _Server:
    """A model server end that accepts one link and receives on a thread, keeping what it got."""

    def __init__(self, root: Path, codec: str) -> None:
        self.address = str(root / "sock")
        self.listener = _transport(root, codec).listen(self.address)
        self.received: list[object] = []
        self.raised: list[BaseException] = []
        self.link: ShmLink | None = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        self.link = self.listener.accept()
        self.ready.set()
        try:
            while True:
                self.received.append(self.link.receive())
        except BaseException as exc:
            self.raised.append(exc)

    def close(self) -> None:
        if self.link is not None:
            self.link.close()
        self.listener.close()
        self.thread.join(timeout=5)


def _wait_for(condition: object, seconds: float = 5.0) -> None:
    event = threading.Event()
    for _ in range(int(seconds * 100)):
        if condition():  # ty: ignore[call-non-callable]
            return
        event.wait(0.01)
    raise AssertionError("the condition did not hold in time")


def test_a_step_a_signal_and_a_result_cross_with_their_types(root: Path) -> None:
    server = _Server(root, "typed")
    session = _transport(root, "typed").connect(server.address, 0, timeout=5)
    try:
        session.send(Hello(slot=0))
        latent = np.ones((4, 64, 64), np.float16)
        session.send(Step(request_id=1, timeout=None, payload=Tick(3, latent, "walk")))
        session.send(Signal(Stop(reason="done")))
        _wait_for(lambda: len(server.received) == 3)
        hello, step, signal = server.received
        assert hello == Hello(slot=0)
        assert isinstance(step, Step)
        assert type(step.payload) is Tick
        np.testing.assert_array_equal(step.payload.latent, latent)
        assert (step.payload.tick, step.payload.prompt) == (3, "walk")
        assert signal == Signal(Stop(reason="done"))

        assert server.link is not None
        image = np.arange(64 * 48 * 3, dtype=np.uint8).reshape(64, 48, 3)
        server.link.send(Result(request_id=1, output=Frame(image, (64, 48))))
        result = session.receive()
        assert type(result.output) is Frame
        assert result.output.sizes == (64, 48)
        np.testing.assert_array_equal(result.output.image, image)
    finally:
        session.close()
        server.close()


def test_a_failure_reaches_the_session_as_its_exception(root: Path) -> None:
    server = _Server(root, "typed")
    session = _transport(root, "typed").connect(server.address, 0, timeout=5)
    try:
        session.send(Hello(slot=0))
        server.ready.wait(5)
        assert server.link is not None
        server.link.send(failure(4, KeyError("missing")))
        answer = session.receive()
        assert isinstance(answer, Failed)
        assert answer.request_id == 4
        error = error_of(answer)
        assert type(error) is KeyError
        assert error.args == ("missing",)
    finally:
        session.close()
        server.close()


def test_a_payload_the_codec_does_not_carry_is_refused_and_the_link_goes_on(root: Path) -> None:
    server = _Server(root, "typed")
    session = _transport(root, "typed").connect(server.address, 0, timeout=5)
    try:
        with pytest.raises(TypeError, match=r"NotRegistered.*@payload_type"):
            session.send(Step(request_id=1, timeout=None, payload=NotRegistered(1)))
        session.send(Step(request_id=2, timeout=None, payload=Tick(1, np.zeros(4))))
        _wait_for(lambda: len(server.received) == 1)
        assert server.received[0].request_id == 2  # ty: ignore[unresolved-attribute]
    finally:
        session.close()
        server.close()


def test_a_pickled_step_after_the_setup_is_refused_without_running_it(root: Path) -> None:
    marker = root / "marker"
    server = _Server(root, "typed")
    session = _transport(root, "typed").connect(server.address, 0, timeout=5)
    try:
        session.send(Hello(slot=0))
        session._stream.send_bytes(pickle.dumps(Step(1, None, _Marker(str(marker)))))
        _wait_for(lambda: server.raised)
        assert [type(exc) for exc in server.raised] == [ProtocolError]
        assert not marker.exists()
    finally:
        session.close()
        server.close()


def test_a_pickled_hello_is_refused_without_running_it_and_told_the_fix(root: Path) -> None:
    marker = root / "marker"
    server = _Server(root, "typed")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(server.address)
    stream = StreamLink(sock)
    try:
        stream.send_bytes(pickle.dumps(_Marker(str(marker))))
        answer = typed.decode(stream.receive_bytes(), None)
        _wait_for(lambda: server.raised)
        assert isinstance(answer, ShmRefused)
        assert "REACTOR_MODEL_SERVER_CODEC" in answer.reason
        assert [type(exc) for exc in server.raised] == [ProtocolError]
        assert not marker.exists()
    finally:
        stream.close()
        server.close()


@pytest.mark.parametrize(
    ("session_codec", "server_codec"), [("pickle", "typed"), ("typed", "pickle")]
)
def test_ends_with_different_codecs_fail_at_connect_naming_the_setting(
    root: Path, session_codec: str, server_codec: str
) -> None:
    server = _Server(root, server_codec)
    try:
        with pytest.raises(ModelServerUnreachable) as raised:
            _transport(root, session_codec).connect(server.address, 0, timeout=5)
        message = str(raised.value)
        assert "REACTOR_MODEL_SERVER_CODEC" in message
        assert f"with {session_codec} and its peer with {server_codec}" in message
        _wait_for(lambda: server.raised)
        assert [type(exc) for exc in server.raised] == [ProtocolError]
    finally:
        server.close()


def test_a_typed_server_reads_a_typed_hello_with_a_bad_prefix_as_a_refusal(root: Path) -> None:
    server = _Server(root, "typed")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(server.address)
    stream = StreamLink(sock)
    try:
        stream.send_bytes(typed.encode(ShmHello(0, "../escape"), None))
        answer = typed.decode(stream.receive_bytes(), None)
        assert isinstance(answer, ShmRefused)
        assert "invalid request prefix" in answer.reason
    finally:
        stream.close()
        server.close()


def _unknown_record() -> bytes:
    """A typed frame of a record no process registered, as a newer runtime's hello is."""
    frame = typed.encode(Stop("r"), None)
    assert frame.count(b"Stop") == 1
    return frame.replace(b"Stop", b"Stup")


@pytest.mark.parametrize(
    ("frame", "named"),
    [(_unknown_record, "did not register"), (lambda: typed.encode(Stop("r"), None), "Stop")],
    ids=["unknown type", "not a hello"],
)
def test_a_typed_hello_the_server_cannot_read_is_refused_naming_the_setting(
    root: Path, frame: Callable[[], bytes], named: str
) -> None:
    server = _Server(root, "typed")
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.connect(server.address)
    stream = StreamLink(sock)
    try:
        stream.send_bytes(frame())
        answer = typed.decode(stream.receive_bytes(deadline=time.monotonic() + 5), None)
        _wait_for(lambda: server.raised)
        assert isinstance(answer, ShmRefused)
        assert "REACTOR_MODEL_SERVER_CODEC" in answer.reason
        assert "same runtime version" in answer.reason
        assert named in answer.reason
        assert [type(exc) for exc in server.raised] == [ProtocolError]
    finally:
        stream.close()
        server.close()


@pytest.mark.parametrize("codec", ["pickle", "typed"])
def test_a_stream_link_carries_messages_in_its_codec(codec: str) -> None:
    left, right = socket.socketpair()
    a, b = StreamLink(left, codec=codec), StreamLink(right, codec=codec)
    try:
        a.send(Step(request_id=1, timeout=0.5, payload=Tick(2, np.arange(3))))
        step = b.receive()
        assert type(step.payload) is Tick
        np.testing.assert_array_equal(step.payload.latent, np.arange(3))
    finally:
        a.close()
        b.close()
        with pytest.raises(Closed):
            b.receive()


def test_a_typed_stream_link_names_the_fix_for_a_pickle_peer() -> None:
    left, right = socket.socketpair()
    a, b = StreamLink(left, codec="pickle"), StreamLink(right, codec="typed")
    try:
        a.send(Hello(slot=0))
        with pytest.raises(ProtocolError, match="REACTOR_MODEL_SERVER_CODEC"):
            b.receive()
    finally:
        a.close()
        b.close()


def test_an_unknown_codec_is_refused(root: Path) -> None:
    with pytest.raises(ValueError, match="unknown link codec 'json'"):
        _transport(root, "json")
