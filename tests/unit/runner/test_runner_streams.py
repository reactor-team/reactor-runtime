"""The runner and the streams a client sends on the data channel: opened, fed, ended, refused."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from reactor_runtime import ApplicationError, Audio, MediaInput, ReactorApp, protocol
from reactor_runtime.codes import STREAM_REFUSED, UNKNOWN_STREAM_TOPIC
from reactor_runtime.core import (
    ConnectionCapabilities,
    ConnId,
    InputFrame,
    MediaChunk,
    RuntimeConfig,
)
from reactor_runtime.runner.runner import Runner
from reactor_wire.v1 import common_pb2, data_pb2

V1 = protocol.ProtocolVersion.V1
DATA = protocol.Channel.DATA
SERVER = protocol.Direction.SERVER
TOPIC = "speech.in"


class AgentAudio(Audio):
    sample_rate = 24_000


class Speech(MediaInput):
    agent_audio: AgentAudio


class Talker(ReactorApp):
    speech: Speech

    async def process_input(self) -> None:
        raise ApplicationError("this model only listens")


class V1Connection:
    """A v1 connection that records the frames sent down its data channel."""

    def __init__(self, cid: int) -> None:
        self.id = ConnId(cid)
        self.capabilities = ConnectionCapabilities(carries_video=False)
        self.protocol_version = V1
        self.sent: list[bytes | str] = []

    max_message_size = 64 * 1024 * 1024
    message_chunking = True

    async def send_step_result(self, payload: bytes) -> bool:
        self.send_message(payload)
        return True

    def send_message(self, payload: bytes | str) -> None:
        self.sent.append(payload)

    def send_control(self, payload: bytes | str) -> None: ...

    def send_media(self, chunk: MediaChunk) -> None: ...

    def flush_media(self, *, hold: bool = False) -> None: ...

    def set_media_rate(self, fps: float) -> None: ...

    def set_media_depth(self, depth: int) -> None: ...

    def resume_track(self, name: str) -> None: ...

    def pause_track(self, name: str) -> None: ...

    async def close(self) -> None: ...

    def errors(self) -> list[common_pb2.Error]:
        codec = protocol.select(V1)
        errors: list[common_pb2.Error] = []
        for frame in self.sent:
            message = codec.decode(frame, DATA, SERVER)
            assert isinstance(message, data_pb2.DataServerMessage)
            assert message.kind == common_pb2.MessageKind.MESSAGE_KIND_NOTIFICATION
            errors.append(message.error)
        return errors


@pytest.fixture(autouse=True)
def _seed_registries(
    isolate_interface_registries: None, register_model: Callable[[type], None]
) -> None:
    register_model(Talker)


@pytest.fixture
async def runner(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr("reactor_runtime.runner.runner.import_model_class", lambda ref: Talker)
    runner = Runner(RuntimeConfig(model_ref="fake:Talker", streams={TOPIC: "agent_audio"}))
    await runner.start()
    try:
        yield runner
    finally:
        await runner.stop()


def _pushed(runner: Runner, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, InputFrame]]:
    """Record every frame the runner pushes to the model's input tracks."""
    assert runner._bridge is not None
    pushed: list[tuple[str, InputFrame]] = []

    def push(track: str, frame: InputFrame, source: ConnId | None = None, session: int = 0) -> int:
        pushed.append((track, frame))
        return 0

    monkeypatch.setattr(runner._bridge, "push_media", push)
    return pushed


def _chunk(
    stream_id: str,
    samples: int,
    *,
    topic: str = "",
    attributes: dict[str, str] | None = None,
    end: bool = False,
) -> bytes:
    return data_pb2.DataClientMessage(
        stream_chunk=data_pb2.StreamChunk(
            stream_id=stream_id,
            topic=topic,
            attributes=attributes or {},
            content=np.ones(samples, dtype="<i2").tobytes(),
            end=end,
        )
    ).SerializeToString()


async def _send(runner: Runner, conn: V1Connection, *chunks: bytes) -> None:
    for chunk in chunks:
        runner.message_received(conn.id, chunk, V1, DATA)
    # Each frame is handled by a task on the runner's loop.
    await asyncio.sleep(0.05)


def _metadata(frame: InputFrame) -> dict[str, Any]:
    return json.loads(frame.metadata or b"{}")


async def test_a_stream_feeds_its_input_track_and_ends_with_an_empty_frame(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    conn = V1Connection(1001)
    runner.connection_opened(conn)

    await _send(
        runner,
        conn,
        _chunk("reply-1", 480, topic=TOPIC, attributes={"sample_rate": "24000"}),
        _chunk("reply-1", 240, end=True),
    )

    assert [(track, frame.data.shape) for track, frame in pushed] == [
        ("agent_audio", (1, 240)),
        ("agent_audio", (1, 240)),
        ("agent_audio", (1, 240)),
        ("agent_audio", (1, 0)),
    ]
    assert _metadata(pushed[0][1])["stream_id"] == "reply-1"
    assert _metadata(pushed[-1][1]) == {"stream_id": "reply-1", "ended": True}
    assert conn.errors() == []


async def test_a_stream_sent_whole_is_one_chunk(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    conn = V1Connection(1001)
    runner.connection_opened(conn)

    await _send(runner, conn, _chunk("whole", 240, topic=TOPIC, end=True))

    assert [frame.data.shape for _, frame in pushed] == [(1, 240), (1, 0)]


async def test_a_stream_on_a_topic_no_track_takes_is_refused_once(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    conn = V1Connection(1001)
    runner.connection_opened(conn)

    await _send(runner, conn, _chunk("s", 240, topic="elsewhere"), _chunk("s", 240, end=True))

    (error,) = conn.errors()
    assert error.code == UNKNOWN_STREAM_TOPIC
    assert "elsewhere" in error.message
    assert error.stream_id == "s"
    assert not error.HasField("track")
    assert pushed == []


async def test_a_stepped_session_refuses_a_stream(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({"generation": "stepped"})
    conn = V1Connection(1001)
    runner.connection_opened(conn)

    await _send(runner, conn, _chunk("s", 240, topic=TOPIC, end=True))

    (error,) = conn.errors()
    assert error.code == STREAM_REFUSED
    assert error.track == "agent_audio"
    assert "stepped session" in error.message
    assert pushed == []


async def test_a_stream_for_a_track_another_client_holds_is_refused(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    holder, other = V1Connection(1001), V1Connection(1002)
    runner.connection_opened(holder)
    runner.connection_opened(other)

    await _send(runner, holder, _chunk("a", 240, topic=TOPIC))
    await _send(runner, other, _chunk("b", 240, topic=TOPIC, end=True))

    (error,) = other.errors()
    assert error.code == STREAM_REFUSED
    assert error.track == "agent_audio"
    assert "another client holds" in error.message
    assert [_metadata(frame)["stream_id"] for _, frame in pushed] == ["a"]


async def test_a_client_sends_one_stream_after_another_on_the_track_it_holds(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    conn = V1Connection(1001)
    runner.connection_opened(conn)

    await _send(
        runner,
        conn,
        _chunk("reply-1", 240, topic=TOPIC, end=True),
        _chunk("reply-2", 240, topic=TOPIC, end=True),
    )

    assert conn.errors() == []
    ended = [_metadata(frame)["stream_id"] for _, frame in pushed if frame.data.size == 0]
    assert ended == ["reply-1", "reply-2"]


async def test_a_client_that_disconnects_ends_its_open_stream(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    conn = V1Connection(1001)
    runner.connection_opened(conn)
    await _send(runner, conn, _chunk("open", 240, topic=TOPIC))

    runner.connection_closed(conn.id)

    assert _metadata(pushed[-1][1]) == {"stream_id": "open", "ended": True}
    assert runner._input_streams is not None
    assert runner._input_streams.open_count == 0


@pytest.mark.parametrize(
    ("attributes", "reason"),
    [
        ({"sample_rate": "1000"}, "out of range"),
        ({"num_channels": "9"}, "out of range"),
        ({"sample_rate": "fast"}, "out of range"),
    ],
)
async def test_a_stream_in_an_unusable_format_is_refused(
    runner: Runner, monkeypatch: pytest.MonkeyPatch, attributes: dict[str, str], reason: str
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    conn = V1Connection(1001)
    runner.connection_opened(conn)

    await _send(runner, conn, _chunk("bad", 240, topic=TOPIC, attributes=attributes, end=True))

    (error,) = conn.errors()
    assert (error.code, error.track, error.stream_id) == (STREAM_REFUSED, "agent_audio", "bad")
    assert reason in error.message
    assert pushed == []


async def test_a_second_stream_with_an_open_id_is_refused_and_the_first_goes_on(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    conn = V1Connection(1001)
    runner.connection_opened(conn)

    await _send(
        runner,
        conn,
        _chunk("reply", 240, topic=TOPIC),
        _chunk("reply", 240, topic=TOPIC),
        _chunk("reply", 240, end=True),
    )

    (error,) = conn.errors()
    assert (error.code, error.stream_id) == (STREAM_REFUSED, "reply")
    assert "already open" in error.message
    assert [frame.data.shape for _, frame in pushed] == [(1, 240), (1, 240), (1, 0)]


async def test_a_stream_past_the_open_bound_is_refused(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    conn = V1Connection(1001)
    runner.connection_opened(conn)

    await _send(runner, conn, *(_chunk(f"s{i}", 0, topic=TOPIC) for i in range(5)))

    (error,) = conn.errors()
    assert (error.code, error.stream_id) == (STREAM_REFUSED, "s4")
    assert "already open on the topic" in error.message
    assert pushed == []


async def test_a_new_handle_on_the_same_connection_id_ends_the_old_wires_streams(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    first = V1Connection(1001)
    runner.connection_opened(first)
    await _send(runner, first, _chunk("reply", 240, topic=TOPIC))

    again = V1Connection(1001)
    runner.connection_opened(again)
    await _send(runner, again, _chunk("reply", 240, topic=TOPIC, end=True))

    assert again.errors() == []
    ended = [_metadata(frame) for _, frame in pushed if frame.data.size == 0]
    assert ended == [{"stream_id": "reply", "ended": True}] * 2


async def test_giving_up_the_track_ends_the_streams_sent_to_it(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    runner.start_session({})
    holder, other = V1Connection(1001), V1Connection(1002)
    runner.connection_opened(holder)
    runner.connection_opened(other)
    await _send(runner, holder, _chunk("a", 240, topic=TOPIC))

    runner.unpublish_track(holder.id, "agent_audio")
    await _send(runner, other, _chunk("b", 240, topic=TOPIC, end=True))

    assert _metadata(pushed[1][1]) == {"stream_id": "a", "ended": True}
    assert other.errors() == []
    assert _metadata(pushed[-1][1]) == {"stream_id": "b", "ended": True}


async def test_the_end_of_the_session_ends_every_open_stream(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner.start_session({})
    conn = V1Connection(1001)
    runner.connection_opened(conn)
    await _send(runner, conn, _chunk("open", 240, topic=TOPIC))
    assert runner._input_streams is not None
    assert runner._input_streams.open_count == 1

    runner.stop_session()
    await runner._drain_teardown()

    assert runner._input_streams.open_count == 0


async def test_an_eviction_ends_every_open_stream(runner: Runner) -> None:
    runner.start_session({})
    conn = V1Connection(1001)
    runner.connection_opened(conn)
    await _send(runner, conn, _chunk("open", 240, topic=TOPIC))
    assert runner._input_streams is not None
    assert runner._input_streams.open_count == 1

    runner._on_model_failure(RuntimeError("gpu fell off"))
    # The eviction runs as a callback on the runner's loop.
    await asyncio.sleep(0.05)

    assert runner._input_streams.open_count == 0
