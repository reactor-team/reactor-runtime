import struct
from typing import Any

import pytest

from reactor_runtime import protocol
from reactor_runtime.protocol.common import dict_to_struct
from reactor_wire.v1 import (
    common_pb2,
    control_pb2,
    data_pb2,
    model_pb2,
    platform_pb2,
    step_pb2,
    track_pb2,
)

K = common_pb2.MessageKind
CLIENT = protocol.Direction.CLIENT
SERVER = protocol.Direction.SERVER
DATA = protocol.Channel.DATA
CONTROL = protocol.Channel.CONTROL

# One case per message the runtime and its clients exchange, with the
# direction it travels.
CASES = [
    pytest.param(
        data_pb2.DataClientMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION,
            command=model_pb2.Command(
                type="set_prompt", data=dict_to_struct({"prompt": "hi", "strength": 0.5})
            ),
        ),
        CLIENT,
        id="command",
    ),
    pytest.param(
        data_pb2.DataClientMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION,
            command=model_pb2.Command(
                type="set_image",
                data=dict_to_struct({}),
                uploads={
                    "image": model_pb2.UploadReference(
                        upload_id="u1", name="a.png", mime_type="image/png", size=10
                    )
                },
            ),
        ),
        CLIENT,
        id="command-with-uploads",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION, ping=platform_pb2.Ping()
        ),
        CLIENT,
        id="ping",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            kind=K.MESSAGE_KIND_REQUEST, request_schema=platform_pb2.RequestSchema()
        ),
        CLIENT,
        id="request-schema",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION,
            file_uploaded=platform_pb2.FileUploaded(
                upload_id="u1", name="a.png", mime_type="image/png", size=10
            ),
        ),
        CLIENT,
        id="file-uploaded",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            kind=K.MESSAGE_KIND_REQUEST,
            request_clip=platform_pb2.RequestClip(duration_seconds=5.0),
        ),
        CLIENT,
        id="request-clip",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            kind=K.MESSAGE_KIND_REQUEST, request_recording=platform_pb2.RequestRecording()
        ),
        CLIENT,
        id="request-recording",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            request_id="ctrl_1",
            kind=K.MESSAGE_KIND_REQUEST,
            publish_track=track_pb2.PublishTrack(name="VideoIn"),
        ),
        CLIENT,
        id="publish-track",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION, pause_track=track_pb2.PauseTrack(name="VideoIn")
        ),
        CLIENT,
        id="pause-track",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION, resume_track=track_pb2.ResumeTrack(name="VideoIn")
        ),
        CLIENT,
        id="resume-track",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION,
            unpublish_track=track_pb2.UnpublishTrack(name="VideoIn"),
        ),
        CLIENT,
        id="unpublish-track",
    ),
    pytest.param(
        data_pb2.DataServerMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION,
            message=model_pb2.ModelMessage(type="progress", data=dict_to_struct({"pct": 50.0})),
        ),
        SERVER,
        id="model-message",
    ),
    pytest.param(
        control_pb2.ControlServerMessage(
            kind=K.MESSAGE_KIND_RESPONSE,
            model_schema=platform_pb2.ModelSchema(openapi=dict_to_struct({"openapi": "3.1.0"})),
        ),
        SERVER,
        id="model-schema",
    ),
    pytest.param(
        control_pb2.ControlServerMessage(
            kind=K.MESSAGE_KIND_RESPONSE,
            clip_ready=platform_pb2.ClipReady(
                session_id="s1",
                kind="snap",
                start_marker=1.0,
                end_marker=2.0,
                now_marker=1.5,
                predicted_ready_at_ms=1234,
                playlist_url="https://x/p.m3u8",
            ),
        ),
        SERVER,
        id="clip-ready",
    ),
    pytest.param(
        control_pb2.ControlServerMessage(
            kind=K.MESSAGE_KIND_RESPONSE,
            clip_ready=platform_pb2.ClipReady(
                session_id="s1",
                kind="recording",
                start_marker=1.0,
                end_marker=2.0,
                now_marker=1.5,
                predicted_ready_at_ms=1234,
                playlist_url="https://x/p.m3u8",
            ),
        ),
        SERVER,
        id="clip-ready-no-marker",
    ),
    pytest.param(
        control_pb2.ControlServerMessage(
            kind=K.MESSAGE_KIND_RESPONSE,
            clip_failed=platform_pb2.ClipFailed(reason="recorder disabled"),
        ),
        SERVER,
        id="clip-failed",
    ),
    pytest.param(
        control_pb2.ControlServerMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION,
            moderation=platform_pb2.Moderation(
                action="terminate",
                input_kind="text",
                command="set_prompt",
                categories=["sexual"],
                message="Session terminated due to policy violation.",
            ),
        ),
        SERVER,
        id="moderation",
    ),
    pytest.param(
        control_pb2.ControlServerMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION,
            session_ended=platform_pb2.SessionEnded(
                reason="Session ended: the model was updated.",
            ),
        ),
        SERVER,
        id="session-ended",
    ),
    pytest.param(
        control_pb2.ControlServerMessage(
            request_id="ctrl_1",
            kind=K.MESSAGE_KIND_RESPONSE,
            publish_track=track_pb2.PublishTrackResponse(),
        ),
        SERVER,
        id="publish-track-response",
    ),
    pytest.param(
        control_pb2.ControlServerMessage(
            request_id="ctrl_1",
            kind=K.MESSAGE_KIND_RESPONSE,
            error=common_pb2.Error(code="PUBLISHER_SLOT_TAKEN", message="taken"),
        ),
        SERVER,
        id="publish-track-error",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION,
            client_stats=platform_pb2.ClientStats(
                track_stats=[
                    platform_pb2.ClientTrackStat(
                        track_name="main_video", kind=platform_pb2.TRACK_KIND_VIDEO
                    )
                ]
            ),
        ),
        CLIENT,
        id="client-stats",
    ),
    pytest.param(
        data_pb2.DataClientMessage(kind=K.MESSAGE_KIND_RESPONSE, error=common_pb2.Error(code="x")),
        CLIENT,
        id="data-client-error",
    ),
    pytest.param(
        data_pb2.DataServerMessage(kind=K.MESSAGE_KIND_RESPONSE, error=common_pb2.Error(code="x")),
        SERVER,
        id="data-server-error",
    ),
    pytest.param(
        control_pb2.ControlClientMessage(
            kind=K.MESSAGE_KIND_RESPONSE, error=common_pb2.Error(code="x")
        ),
        CLIENT,
        id="control-client-error",
    ),
]


@pytest.mark.parametrize(("message", "direction"), CASES)
def test_v1_message_roundtrip(message: protocol.Message, direction: protocol.Direction) -> None:
    codec = protocol.select(protocol.ProtocolVersion.V1)
    out_channel, frame = codec.encode(message)
    # v1 maps each message to its own channel.
    assert out_channel is protocol.logical_channel(message)
    assert isinstance(frame, bytes)
    assert codec.decode(frame, out_channel, direction) == message


_STEP_MESSAGES = [
    (
        data_pb2.DataClientMessage(
            kind=K.MESSAGE_KIND_NOTIFICATION,
            push_frames=step_pb2.PushFrames(
                tracks=[
                    step_pb2.TrackFrames(
                        track="webcam",
                        kind=platform_pb2.TRACK_KIND_VIDEO,
                        frames=[
                            step_pb2.Frame(
                                encoding=step_pb2.FRAME_ENCODING_RAW,
                                dtype="uint8",
                                shape=[1, 1, 3],
                                data=b"abc",
                            )
                        ],
                    )
                ]
            ),
        ),
        CLIENT,
    ),
    (
        data_pb2.DataClientMessage(
            request_id="s1",
            kind=K.MESSAGE_KIND_REQUEST,
            request_step=step_pb2.RequestStep(
                state=dict_to_struct({"prompt": "a"}),
                commands=[model_pb2.Command(type="reset", data=dict_to_struct({}))],
                media_input=[
                    step_pb2.TrackFrames(
                        track="webcam",
                        kind=platform_pb2.TRACK_KIND_VIDEO,
                        frames=[
                            step_pb2.Frame(
                                encoding=step_pb2.FRAME_ENCODING_RAW,
                                dtype="uint8",
                                shape=[1, 1, 3],
                                data=b"abc",
                                metadata=b"{}",
                                capture_time_us=7,
                            )
                        ],
                    )
                ],
            ),
        ),
        CLIENT,
    ),
    (
        data_pb2.DataServerMessage(
            request_id="s1",
            kind=K.MESSAGE_KIND_RESPONSE,
            step_result=step_pb2.StepResult(
                step=1, tracks=[step_pb2.TrackFrames(track="main_video", rate=24.0)]
            ),
        ),
        SERVER,
    ),
    (
        data_pb2.DataServerMessage(
            request_id="s1d",
            kind=K.MESSAGE_KIND_RESPONSE,
            step_result=step_pb2.StepResult(step=2, data=b'{"action": [0.1, 0.2]}'),
        ),
        SERVER,
    ),
    (
        data_pb2.DataServerMessage(
            request_id="s2",
            kind=K.MESSAGE_KIND_RESPONSE,
            step_result=step_pb2.StepResult(
                failure_code=step_pb2.STEP_FAILURE_CODE_NOT_READY, error="not running"
            ),
        ),
        SERVER,
    ),
    (
        data_pb2.DataServerMessage(
            request_id="s3",
            kind=K.MESSAGE_KIND_RESPONSE,
            step_result=step_pb2.StepResult(
                failure_code=step_pb2.STEP_FAILURE_CODE_COMMAND_FAILED,
                error="tag failed (queue_full): the queue is full",
                code="queue_full",
                entry="commands[2]",
            ),
        ),
        SERVER,
    ),
]


@pytest.mark.parametrize(("message", "direction"), _STEP_MESSAGES)
def test_v1_roundtrips_step_messages_on_the_data_channel(
    message: protocol.Message, direction: protocol.Direction
) -> None:
    codec = protocol.select(protocol.ProtocolVersion.V1)
    out_channel, frame = codec.encode(message)
    assert out_channel is DATA
    assert codec.decode(frame, out_channel, direction) == message


def test_a_step_result_without_a_step_number_reads_as_zero() -> None:
    codec = protocol.select(protocol.ProtocolVersion.V1)
    ended = step_pb2.StepResult(failure_code=step_pb2.STEP_FAILURE_CODE_SESSION_ENDED)
    message = data_pb2.DataServerMessage(
        request_id="s", kind=K.MESSAGE_KIND_RESPONSE, step_result=ended
    )
    out_channel, frame = codec.encode(message)
    decoded = codec.decode(frame, out_channel, SERVER)
    assert isinstance(decoded, data_pb2.DataServerMessage)
    assert decoded.step_result.step == 0
    assert not decoded.step_result.HasField("code")
    assert not decoded.step_result.HasField("entry")


def test_a_step_result_without_data_has_no_data_tag() -> None:
    result = step_pb2.StepResult(step=1, elapsed_seconds=0.5)
    # Field 1 (varint 1), then field 3 (fixed64 0.5): no tag for data.
    assert result.SerializeToString() == b"\x08\x01\x19" + struct.pack("<d", 0.5)
    assert not step_pb2.StepResult.FromString(result.SerializeToString()).HasField("data")


def test_a_step_result_keeps_empty_data_apart_from_no_data() -> None:
    empty = step_pb2.StepResult(step=1, data=b"")
    decoded = step_pb2.StepResult.FromString(empty.SerializeToString())
    assert decoded.HasField("data")
    assert decoded.data == b""


def test_every_payload_variant_is_covered() -> None:
    # Guard against adding a message to the schema without a roundtrip case.
    message_types: list[Any] = [
        data_pb2.DataClientMessage,
        data_pb2.DataServerMessage,
        control_pb2.ControlClientMessage,
        control_pb2.ControlServerMessage,
    ]
    covered: set[tuple[str, str | None]] = set()
    for case in CASES:
        message: Any = case.values[0]
        covered.add((type(message).__name__, message.WhichOneof("payload")))
    for message, _ in _STEP_MESSAGES:
        covered.add((type(message).__name__, message.WhichOneof("payload")))
    for message_type in message_types:
        name = message_type.__name__
        for field in message_type.DESCRIPTOR.oneofs_by_name["payload"].fields:
            key = (name, field.name)
            assert key in covered, f"{name}.{field.name} has no roundtrip case"


def test_select_returns_versioned_codec() -> None:
    assert protocol.select(protocol.ProtocolVersion.V1).version is protocol.ProtocolVersion.V1


_CLIP = {
    "session_id": "rec-1",
    "kind": "snap",
    "start_marker": 1.0,
    "end_marker": 2.0,
    "now_marker": 2.0,
    "predicted_ready_at_ms": 123,
    "playlist_url": "/clips?session_id=rec-1&start=1.000&end=2.000",
}


def test_v1_clip_ready_rides_control_correlated_by_id() -> None:
    codec = protocol.select(protocol.ProtocolVersion.V1)
    channel, frame = codec.encode_clip_ready("ctrl_1", _CLIP)
    assert channel is CONTROL
    decoded = codec.decode(frame, CONTROL, SERVER)
    assert isinstance(decoded, control_pb2.ControlServerMessage)
    assert decoded.request_id == "ctrl_1"
    assert decoded.clip_ready.kind == "snap"


def test_v1_clip_failed_carries_its_reason_and_id() -> None:
    codec = protocol.select(protocol.ProtocolVersion.V1)
    channel, frame = codec.encode_clip_failed("ctrl_2", "recorder disabled")
    assert channel is CONTROL
    decoded = codec.decode(frame, CONTROL, SERVER)
    assert isinstance(decoded, control_pb2.ControlServerMessage)
    assert decoded.request_id == "ctrl_2"
    assert decoded.clip_failed.reason == "recorder disabled"


def test_v1_command_ack_is_a_bodyless_response() -> None:
    codec = protocol.select(protocol.ProtocolVersion.V1)
    channel, frame = codec.encode_command_ack("req-1")
    assert channel is DATA
    decoded = codec.decode(frame, DATA, SERVER)
    assert isinstance(decoded, data_pb2.DataServerMessage)
    assert decoded.request_id == "req-1"
    assert decoded.kind == K.MESSAGE_KIND_RESPONSE
    assert decoded.WhichOneof("payload") is None


def test_v1_command_error_carries_its_code_and_detail() -> None:
    codec = protocol.select(protocol.ProtocolVersion.V1)
    channel, frame = codec.encode_command_error("req-2", "invalid_command", "value out of range")
    assert channel is DATA
    decoded = codec.decode(frame, DATA, SERVER)
    assert isinstance(decoded, data_pb2.DataServerMessage)
    assert decoded.request_id == "req-2"
    assert decoded.kind == K.MESSAGE_KIND_RESPONSE
    assert decoded.error.code == "invalid_command"
    assert decoded.error.message == "value out of range"


def test_v1_moderation_rides_control_as_an_uncorrelated_notification() -> None:
    codec = protocol.select(protocol.ProtocolVersion.V1)
    channel, frame = codec.encode_moderation(action="terminate", message="policy violation")
    assert channel is CONTROL
    decoded = codec.decode(frame, CONTROL, SERVER)
    assert isinstance(decoded, control_pb2.ControlServerMessage)
    assert decoded.kind == K.MESSAGE_KIND_NOTIFICATION
    assert decoded.request_id == ""
    assert decoded.WhichOneof("payload") == "moderation"
    assert decoded.moderation.action == "terminate"
    assert decoded.moderation.message == "policy violation"


def test_v1_session_ended_rides_control_as_an_uncorrelated_notification() -> None:
    codec = protocol.select(protocol.ProtocolVersion.V1)
    channel, frame = codec.encode_session_ended(reason="the model was redeployed")
    assert channel is CONTROL
    decoded = codec.decode(frame, CONTROL, SERVER)
    assert isinstance(decoded, control_pb2.ControlServerMessage)
    assert decoded.kind == K.MESSAGE_KIND_NOTIFICATION
    assert decoded.request_id == ""
    assert decoded.WhichOneof("payload") == "session_ended"
    assert decoded.session_ended.reason == "the model was redeployed"
