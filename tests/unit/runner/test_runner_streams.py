"""The runner and the streams a client pushes on the data channel: opened, fed, ended, refused."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pytest

from reactor_runtime import ApplicationError, Audio, MediaInput, Output, ReactorApp, Video, protocol
from reactor_runtime.codes import STREAM_REFUSED
from reactor_runtime.core import (
    ConnectionCapabilities,
    ConnId,
    InputFrame,
    MediaChunk,
    RuntimeConfig,
)
from reactor_runtime.runner.runner import Runner
from reactor_runtime.transport.input_streams import MAX_OPEN_INPUT_STREAMS
from reactor_wire.v1 import common_pb2, data_pb2, platform_pb2, step_pb2

V1 = protocol.ProtocolVersion.V1
DATA = protocol.Channel.DATA
SERVER = protocol.Direction.SERVER


class AgentAudio(Audio):
    sample_rate = 24_000


class Speech(MediaInput):
    agent_audio: AgentAudio
    camera: Video


class Face(Output):
    main_video: Video


class Talker(ReactorApp):
    speech: Speech
    face: Face

    async def process_input(self) -> None:
        raise ApplicationError("this model only listens")


class V1Connection:
    """A v1 connection that records the frames sent down its data channel."""

    def __init__(self, cid: int) -> None:
        self.id = ConnId(cid)
        self.capabilities = ConnectionCapabilities(carries_video=False)
        self.protocol_version = V1
        self.sent: list[bytes] = []

    max_message_size = 64 * 1024 * 1024
    message_chunking = True

    async def send_step_result(self, payload: bytes) -> bool:
        self.send_message(payload)
        return True

    def send_message(self, payload: bytes) -> None:
        self.sent.append(payload)

    def send_control(self, payload: bytes) -> None: ...

    def send_media(self, chunk: MediaChunk) -> None: ...

    def flush_media(self, *, hold: bool = False, tracks: frozenset[str] | None = None) -> None: ...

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
    runner = Runner(RuntimeConfig(model_ref="fake:Talker"))
    await runner.start()
    try:
        yield runner
    finally:
        await runner.stop()


def _pushed(runner: Runner, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, InputFrame]]:
    """Record every frame a streamed session writes to the model's input tracks."""
    assert runner._bridge is not None
    pushed: list[tuple[str, InputFrame]] = []

    def push(track: str, frame: InputFrame, source: ConnId | None = None, session: int = 0) -> int:
        pushed.append((track, frame))
        return 0

    monkeypatch.setattr(runner._bridge, "push_media", push)
    return pushed


def _audio(samples: int, *, channels: int = 1, value: int = 1) -> step_pb2.Frame:
    data = np.full((channels, samples), value, dtype="<i2")
    return step_pb2.Frame(
        encoding=step_pb2.FRAME_ENCODING_RAW,
        dtype="int16",
        shape=[channels, samples],
        data=data.tobytes(),
    )


def _picture(value: int) -> step_pb2.Frame:
    data = np.full((2, 2, 3), value, dtype=np.uint8)
    return step_pb2.Frame(
        encoding=step_pb2.FRAME_ENCODING_RAW, dtype="uint8", shape=[2, 2, 3], data=data.tobytes()
    )


def _push(
    stream_id: str | None,
    *frames: step_pb2.Frame,
    track: str = "agent_audio",
    rate: float = 0.0,
    end: bool = False,
    kind: platform_pb2.TrackKind = platform_pb2.TRACK_KIND_UNSPECIFIED,
) -> bytes:
    entry = step_pb2.TrackFrames(track=track, kind=kind, frames=frames, rate=rate, stream_end=end)
    if stream_id is not None:
        entry.stream_id = stream_id
    return data_pb2.DataClientMessage(
        push_frames=step_pb2.PushFrames(tracks=[entry])
    ).SerializeToString()


async def _send(runner: Runner, conn: V1Connection, *pushes: bytes) -> None:
    for push in pushes:
        runner.message_received(conn.id, push, V1, DATA)
    # Each frame is handled by a task on the runner's loop.
    await asyncio.sleep(0.05)


def _metadata(frame: InputFrame) -> dict[str, Any]:
    return json.loads(frame.metadata or b"{}")


def _open(runner: Runner, *cids: int, generation: str | None = None) -> list[V1Connection]:
    runner.start_session({} if generation is None else {"generation": generation})
    conns = [V1Connection(cid) for cid in cids]
    for conn in conns:
        runner.connection_opened(conn)
    return conns


async def test_a_stream_feeds_its_input_track_and_ends_with_an_empty_frame(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(
        runner,
        conn,
        _push("reply-1", _audio(480), rate=24_000),
        _push("reply-1", _audio(240), end=True),
    )

    assert [(track, frame.data.shape) for track, frame in pushed] == [
        ("agent_audio", (1, 240)),
        ("agent_audio", (1, 240)),
        ("agent_audio", (1, 240)),
        ("agent_audio", (1, 0)),
    ]
    assert _metadata(pushed[0][1]) == {
        "stream_id": "reply-1",
        "attributes": {"sample_rate": "24000", "num_channels": "1"},
    }
    assert _metadata(pushed[-1][1]) == {"stream_id": "reply-1", "ended": True}
    assert conn.errors() == []


async def test_a_stereo_stream_at_another_rate_reaches_the_track_in_mono_at_its_rate(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(runner, conn, _push("s", _audio(48_000, channels=2), rate=48_000, end=True))

    audio = [frame for _, frame in pushed if frame.data.size]
    assert all(frame.data.shape[0] == 1 for frame in audio)
    assert abs(sum(frame.data.shape[1] for frame in audio) - 24_000) <= 240
    assert _metadata(audio[0])["attributes"] == {"sample_rate": "48000", "num_channels": "2"}


async def test_a_video_stream_keeps_each_picture_and_ends_with_an_empty_one(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(runner, conn, _push("clip", _picture(1), _picture(2), track="camera", end=True))

    assert [(track, frame.data.shape) for track, frame in pushed] == [
        ("camera", (2, 2, 3)),
        ("camera", (2, 2, 3)),
        ("camera", (0, 0, 3)),
    ]
    assert int(pushed[1][1].data[0, 0, 0]) == 2


async def test_pushed_frames_outside_a_stream_stay_dropped_in_a_streamed_session(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(runner, conn, _push(None, _audio(240)))

    assert pushed == []
    assert conn.errors() == []


async def test_a_stepped_session_takes_a_stream_in_its_place_among_the_pushes(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert runner._bridge is not None
    admitted: list[dict[str, list[InputFrame]]] = []

    def push_frames(
        media_input: Mapping[str, Sequence[Callable[[], InputFrame]]], *, conn_id: ConnId
    ) -> None:
        admitted.append({track: [source() for source in s] for track, s in media_input.items()})

    monkeypatch.setattr(runner._bridge, "push_frames", push_frames)
    [conn] = _open(runner, 1001, generation="stepped")

    await _send(runner, conn, _push("reply", _audio(240)), _push("reply", end=True))

    assert [[f.data.shape for f in batch["agent_audio"]] for batch in admitted] == [
        [(1, 240)],
        [(1, 0)],
    ]
    assert _metadata(admitted[-1]["agent_audio"][0]) == {"stream_id": "reply", "ended": True}
    assert conn.errors() == []


async def test_a_stream_to_a_track_the_model_does_not_take_is_refused_once(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(
        runner,
        conn,
        _push("s", _audio(240), track="main_video"),
        _push("s", _audio(240), track="main_video"),
        _push("s", track="main_video", end=True),
    )

    (error,) = conn.errors()
    assert (error.code, error.track, error.stream_id) == (STREAM_REFUSED, "main_video", "s")
    assert "not an input track" in error.message
    assert pushed == []


async def test_a_refused_stream_id_opens_again_after_its_end(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(
        runner,
        conn,
        _push("s", _audio(240), track="main_video", end=True),
        _push("s", _audio(240), end=True),
    )

    assert len(conn.errors()) == 1
    assert [frame.data.shape for _, frame in pushed] == [(1, 240), (1, 0)]


@pytest.mark.parametrize(
    ("push", "reason"),
    [
        (_push("bad", _audio(240), rate=1_000), "out of range"),
        (_push("bad", _audio(240), kind=platform_pb2.TRACK_KIND_VIDEO), "takes audio, not video"),
    ],
)
async def test_a_stream_the_track_cannot_take_is_refused(
    runner: Runner, monkeypatch: pytest.MonkeyPatch, push: bytes, reason: str
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(runner, conn, push)

    (error,) = conn.errors()
    assert (error.code, error.track, error.stream_id) == (STREAM_REFUSED, "agent_audio", "bad")
    assert reason in error.message
    assert pushed == []


async def test_a_stream_for_a_track_another_client_holds_is_refused(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    holder, other = _open(runner, 1001, 1002)

    await _send(runner, holder, _push("a", _audio(240)))
    await _send(runner, other, _push("b", _audio(240), end=True))

    (error,) = other.errors()
    assert (error.code, error.track) == (STREAM_REFUSED, "agent_audio")
    assert "another client holds" in error.message
    assert [_metadata(frame)["stream_id"] for _, frame in pushed] == ["a"]


async def test_a_client_pushes_one_stream_after_another_on_the_track_it_holds(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(
        runner,
        conn,
        _push("reply-1", _audio(240), end=True),
        _push("reply-2", _audio(240), end=True),
    )

    assert conn.errors() == []
    ended = [_metadata(frame)["stream_id"] for _, frame in pushed if frame.data.size == 0]
    assert ended == ["reply-1", "reply-2"]


async def test_streams_open_on_a_track_at_once_up_to_the_bound(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(runner, conn, *(_push(f"s{i}") for i in range(MAX_OPEN_INPUT_STREAMS + 1)))

    (error,) = conn.errors()
    assert (error.code, error.stream_id) == (STREAM_REFUSED, f"s{MAX_OPEN_INPUT_STREAMS}")
    assert "already open on the track" in error.message
    assert runner._pushed_streams.open_count == MAX_OPEN_INPUT_STREAMS
    assert pushed == []


async def test_a_stream_that_ends_at_the_bound_makes_room_for_the_next(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)
    await _send(runner, conn, *(_push(f"s{i}") for i in range(MAX_OPEN_INPUT_STREAMS + 1)))

    await _send(runner, conn, _push("s0", end=True))
    await _send(runner, conn, _push("replacement", _audio(240), end=True))
    await _send(runner, conn, *(_push(f"s{i}", end=True) for i in range(1, MAX_OPEN_INPUT_STREAMS)))

    assert [error.stream_id for error in conn.errors()] == [f"s{MAX_OPEN_INPUT_STREAMS}"]
    assert any(
        _metadata(frame)["stream_id"] == "replacement" and frame.data.size for _, frame in pushed
    )
    ended = [_metadata(frame)["stream_id"] for _, frame in pushed if frame.data.size == 0]
    assert ended == ["s0", "replacement", *(f"s{i}" for i in range(1, MAX_OPEN_INPUT_STREAMS))]
    assert runner._pushed_streams.open_count == 0


async def test_a_client_that_disconnects_ends_its_open_stream(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)
    await _send(runner, conn, _push("open", _audio(240)))

    runner.connection_closed(conn.id)

    assert _metadata(pushed[-1][1]) == {"stream_id": "open", "ended": True}
    assert runner._pushed_streams.open_count == 0


async def test_a_new_handle_on_the_same_connection_id_ends_the_old_wires_streams(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [first] = _open(runner, 1001)
    await _send(runner, first, _push("reply", _audio(240)))

    again = V1Connection(1001)
    runner.connection_opened(again)
    await _send(runner, again, _push("reply", _audio(240), end=True))

    assert again.errors() == []
    ended = [_metadata(frame) for _, frame in pushed if frame.data.size == 0]
    assert ended == [{"stream_id": "reply", "ended": True}] * 2


async def test_giving_up_the_track_ends_the_streams_pushed_to_it(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    holder, other = _open(runner, 1001, 1002)
    await _send(runner, holder, _push("a", _audio(240)))

    runner.unpublish_track(holder.id, "agent_audio")
    await _send(runner, other, _push("b", _audio(240), end=True))

    assert _metadata(pushed[1][1]) == {"stream_id": "a", "ended": True}
    assert other.errors() == []
    assert _metadata(pushed[-1][1]) == {"stream_id": "b", "ended": True}


async def test_the_end_of_the_session_forgets_every_open_stream(runner: Runner) -> None:
    [conn] = _open(runner, 1001)
    await _send(runner, conn, _push("open", _audio(240)))
    assert runner._pushed_streams.open_count == 1

    runner.stop_session()
    await runner._drain_teardown()

    assert runner._pushed_streams.open_count == 0


async def test_the_session_descriptor_marks_every_input_track_as_taking_streams(
    runner: Runner,
) -> None:
    tracks = {track["name"]: track for track in runner.descriptor()["capabilities"]["tracks"]}

    assert tracks["agent_audio"]["streams"] is True
    assert tracks["camera"]["streams"] is True
    assert "streams" not in tracks["main_video"]


@pytest.mark.parametrize("rate", [float("inf"), float("-inf"), float("nan"), -24_000.0])
async def test_a_stream_whose_rate_is_not_a_positive_number_is_refused(
    runner: Runner, monkeypatch: pytest.MonkeyPatch, rate: float
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(runner, conn, _push("bad", _audio(240), rate=rate))

    (error,) = conn.errors()
    assert (error.code, error.stream_id) == (STREAM_REFUSED, "bad")
    assert "positive number" in error.message
    assert pushed == []


async def test_a_stream_with_no_rate_takes_the_tracks(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(runner, conn, _push("s", _audio(240), rate=0.0))

    assert conn.errors() == []
    assert [frame.data.shape for _, frame in pushed] == [(1, 240)]
    assert "sample_rate" not in _metadata(pushed[0][1])["attributes"]


def _encoded() -> step_pb2.Frame:
    return step_pb2.Frame(encoding=step_pb2.FRAME_ENCODING_H264, data=b"\x00\x00\x00\x01")


@pytest.mark.parametrize(
    ("push", "track", "reason"),
    [
        (_push("bad", _picture(1)), "agent_audio", "audio"),
        (_push("bad", _audio(240), track="camera"), "camera", "video"),
        (_push("bad", _encoded(), track="camera"), "camera", "raw frames only"),
        (_push("bad", _audio(240, channels=9)), "agent_audio", "at most 8 channels"),
    ],
)
async def test_a_first_push_whose_frames_cannot_feed_the_track_refuses_the_stream(
    runner: Runner, monkeypatch: pytest.MonkeyPatch, push: bytes, track: str, reason: str
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(runner, conn, push)

    (error,) = conn.errors()
    assert (error.code, error.track, error.stream_id) == (STREAM_REFUSED, track, "bad")
    assert reason in error.message
    assert pushed == []
    assert runner._pushed_streams.open_count == 0


def _malformed() -> step_pb2.Frame:
    return step_pb2.Frame(
        encoding=step_pb2.FRAME_ENCODING_RAW, dtype="int16", shape=[1, 240], data=b"\x00" * 3
    )


@pytest.mark.parametrize(
    ("frame", "track"),
    [
        (_encoded(), "camera"),
        (_audio(240), "camera"),
        (_audio(240, channels=9), "agent_audio"),
        (_malformed(), "agent_audio"),
    ],
)
async def test_a_later_frame_that_cannot_feed_the_track_is_dropped_and_the_stream_goes_on(
    runner: Runner, monkeypatch: pytest.MonkeyPatch, frame: step_pb2.Frame, track: str
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)
    good = _picture(1) if track == "camera" else _audio(240)

    await _send(
        runner,
        conn,
        _push("s", good, track=track),
        _push("s", frame, track=track),
        _push("s", good, track=track, end=True),
    )

    assert conn.errors() == []
    assert [frame.data.size > 0 for _, frame in pushed] == [True, True, False]


async def test_past_the_refusal_bound_the_oldest_refused_id_is_refused_again(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reactor_runtime.runner.pushed_streams import REFUSED_STREAMS_KEPT

    _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)
    ids = [f"r{i}" for i in range(REFUSED_STREAMS_KEPT + 1)]

    await _send(runner, conn, *(_push(i, _audio(240), track="main_video") for i in ids))
    await _send(runner, conn, _push(ids[1], _audio(240), track="main_video"))
    await _send(runner, conn, _push(ids[0], _audio(240), track="main_video"))

    assert [error.stream_id for error in conn.errors()] == [*ids, ids[0]]


async def test_an_open_stream_id_naming_another_track_is_dropped_without_ending_the_stream(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    await _send(
        runner,
        conn,
        _push("s", _audio(240)),
        _push("s", _picture(1), track="camera"),
        _push("s", track="camera", end=True),
    )

    assert conn.errors() == []
    assert [track for track, _ in pushed] == ["agent_audio"]
    assert runner._pushed_streams.open_count == 1


async def test_a_stepped_stream_push_reaches_the_model_before_the_step_requested_after_it(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert runner._bridge is not None
    events: list[str] = []

    def push_frames(
        media_input: Mapping[str, Sequence[Callable[[], InputFrame]]], *, conn_id: ConnId
    ) -> None:
        events.append("stream frames")

    def submit_step(*args: Any, **kwargs: Any) -> None:
        events.append("step")

    monkeypatch.setattr(runner._bridge, "push_frames", push_frames)
    monkeypatch.setattr(runner._bridge, "submit_step", submit_step)
    [conn] = _open(runner, 1001, generation="stepped")
    step = data_pb2.DataClientMessage(
        request_id="r1",
        kind=common_pb2.MessageKind.MESSAGE_KIND_REQUEST,
        request_step=step_pb2.RequestStep(),
    ).SerializeToString()

    await _send(runner, conn, _push("reply", _audio(240)), step)

    assert events == ["stream frames", "step"]


async def test_a_push_read_after_its_connection_closed_opens_no_stream(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [conn] = _open(runner, 1001)

    runner.message_received(conn.id, _push("late", _audio(240)), V1, DATA)
    runner.connection_closed(conn.id)
    await asyncio.sleep(0.05)

    assert pushed == []
    assert runner._pushed_streams.open_count == 0


async def test_a_push_from_a_replaced_wire_opens_no_stream_on_the_new_one(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed = _pushed(runner, monkeypatch)
    [old] = _open(runner, 1001)

    runner.message_received(old.id, _push("stale", _audio(240)), V1, DATA)
    again = V1Connection(1001)
    runner.connection_opened(again)
    await asyncio.sleep(0.05)

    assert pushed == []
    assert runner._pushed_streams.open_count == 0
    assert again.errors() == []


class _ControlConnection(V1Connection):
    def __init__(self, cid: int) -> None:
        super().__init__(cid)
        self.control: list[bytes] = []

    def send_control(self, payload: bytes) -> None:
        self.control.append(payload)


async def test_a_client_that_claimed_a_track_with_a_stream_may_publish_it(
    runner: Runner, monkeypatch: pytest.MonkeyPatch
) -> None:
    _pushed(runner, monkeypatch)
    runner.start_session({})
    conn = _ControlConnection(1001)
    runner.connection_opened(conn)
    await _send(runner, conn, _push("reply", _audio(240), end=True))

    runner.publish_requested(conn.id, "agent_audio", "pub-1")

    (reply,) = conn.control
    message = protocol.select(V1).decode(reply, protocol.Channel.CONTROL, SERVER)
    assert message.WhichOneof("payload") == "publish_track"
    assert runner._connections.publisher("agent_audio") == conn.id
