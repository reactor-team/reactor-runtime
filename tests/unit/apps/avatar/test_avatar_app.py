"""ReactorAvatarApp in a streamed session: replies, interrupts, reports, controls, failures."""

from __future__ import annotations

import asyncio
import io
import threading
from collections.abc import AsyncIterator

import numpy as np
import pytest
from PIL import Image
from tests.unit.apps.avatar.avatar_harness import CLIENT, PORTRAIT, Face, Harness

from reactor_runtime.apps.avatar import AvatarControls, AvatarInput, AvatarOutput
from reactor_runtime.apps.avatar.contract import SPEECH_RATE
from reactor_runtime.core.fields import InputField
from reactor_runtime.interface.model.contract import ModelContract


class PromptControls(AvatarControls):
    prompt: str = InputField(default="", max_length=100)


class Prompted(Face):
    state: PromptControls


@pytest.fixture
async def face() -> AsyncIterator[Harness[Face]]:
    harness = Harness(Face())
    yield harness
    await harness.stop()


def png(width: int = 4, height: int = 4) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), (9, 9, 9)).save(out, format="PNG")
    return out.getvalue()


def speech_calls(app: Face) -> list[AvatarInput]:
    return [i for i in app.inputs if i.kind == "speech"]


def test_every_avatar_serves_the_same_contract() -> None:
    contract = ModelContract.of(Face)

    assert set(contract.commands) == {
        "set_avatar",
        "set_action",
        "clear_buffer",
        "user_speaking_state",
        "get_state",
    }
    assert {"playback_started", "playback_finished", "avatar_state", "avatar_failed"} <= set(
        contract.messages
    )
    assert set(contract.tracks) == {"agent_audio", "main_video", "main_audio"}
    assert Face.manifest["livekit"]["media_inputs"] == {"lk.audio_stream": "agent_audio"}


async def test_the_first_call_renders_before_any_client_connects() -> None:
    harness = Harness(Face())
    try:
        harness.tasks = [
            asyncio.create_task(harness.app._inbound_loop()),
            asyncio.create_task(harness.app.run()),
        ]
        from reactor_runtime.core.model import SessionStarted

        harness.post(SessionStarted("s", stepped=False, starting_input=False))
        await harness.until(lambda: len(harness.app.inputs) == 1)
        first = harness.app.inputs[0]
        assert first.kind == "silent"
        assert first.portrait is not None
        assert (first.portrait == PORTRAIT).all()
        assert harness.chunks == []

        harness.connect()
        await harness.until(lambda: bool(harness.chunks))
        assert harness.frames()[:5] == [0] * 5
    finally:
        await harness.stop()


async def test_a_reply_plays_with_its_speech_and_is_reported_once(face: Harness[Face]) -> None:
    await face.start()

    face.speak("reply", 0.25)
    await face.until(lambda: bool(face.sent("playback_finished")))

    calls = speech_calls(face.app)
    assert len(calls) == 3
    assert calls[0].portrait is None
    assert (calls[0].audio == 1000).all()
    assert (calls[2].audio[: SPEECH_RATE // 20] == 1000).all()
    assert (calls[2].audio[SPEECH_RATE // 20 :] == 0).all()
    assert int((face.audio() == 1000).sum()) == round(0.25 * SPEECH_RATE)
    assert face.sent("playback_started") == [{}]
    assert face.sent("playback_finished") == [{"playback_position": 0.25, "interrupted": False}]


async def test_replies_play_in_the_order_their_first_frame_arrived(face: Harness[Face]) -> None:
    await face.start()

    face.speak("first", 0.01, end=False, value=1)
    face.speak("second", 0.2, value=2)
    await asyncio.sleep(0.15)
    assert speech_calls(face.app) == []

    face.speak("first", 0.1, value=1)
    await face.until(lambda: len(face.sent("playback_finished")) == 2)

    order = [int(call.audio[0]) for call in speech_calls(face.app)]
    assert order == [1, 1, 2, 2]


async def test_speech_that_carries_no_stream_id_is_dropped(face: Harness[Face]) -> None:
    from typing import cast

    from reactor_runtime.core.values import InputFrame
    from reactor_runtime.interface.internal.input_buffer import InputBuffer

    await face.start()
    track = cast(InputBuffer, face.app.media.agent_audio)
    for _ in range(30):
        track.push(InputFrame(data=np.full((1, 240), 7, np.int16)), CLIENT, face.session)
    await asyncio.sleep(0.2)

    assert speech_calls(face.app) == []


async def test_clear_buffer_cuts_the_reply_and_reports_it_once(face: Harness[Face]) -> None:
    await face.start()
    face.speak("long", 3.0, end=False)
    await face.until(lambda: bool(face.sent("playback_started")))

    face.command("clear_buffer")
    face.command("clear_buffer")
    await face.settle()
    face.speak("long", 0.5)
    face.speak("next", 0.1, value=5)
    await face.until(lambda: len(face.sent("playback_finished")) == 2)

    first, second = face.sent("playback_finished")
    assert first["interrupted"] is True
    assert 0 <= first["playback_position"] < 3.0
    assert second == {"playback_position": 0.1, "interrupted": False}
    assert True in face.flushes
    assert [int(c.audio[0]) for c in speech_calls(face.app)][-1] == 5


async def test_a_reply_that_played_out_is_reported_finished_not_interrupted(
    face: Harness[Face],
) -> None:
    await face.start()
    face.speak("short", 0.05)
    await face.until(lambda: bool(face.sent("playback_started")))
    await asyncio.sleep(0.1)

    face.command("clear_buffer")
    await face.settle()
    await asyncio.sleep(0.05)

    assert face.sent("playback_finished") == [{"playback_position": 0.05, "interrupted": False}]


async def test_an_interrupt_mid_render_reaches_the_model_and_drops_the_call(
    face: Harness[Face],
) -> None:
    await face.start()
    await face.until(lambda: bool(face.chunks))
    face.app.hold = threading.Event()
    face.app.rendering.clear()
    face.speak("reply", 1.0, end=False)
    await face.until(lambda: face.app.rendering.is_set() and bool(speech_calls(face.app)))
    rendering = speech_calls(face.app)[-1]
    shown = len(face.chunks)

    face.command("clear_buffer")
    await face.settle()
    face.app.hold = None

    assert [i.call for i in face.app.interrupts] == [rendering.call]
    await asyncio.sleep(0.1)
    assert rendering.call not in face.frames()[shown * 5 :]


async def test_a_control_applies_from_the_next_call_and_shows_in_avatar_state(
    face: Harness[Face],
) -> None:
    await face.start()
    request = face.command("set_action", action="waves")
    await face.until(lambda: face.app.inputs[-1].controls.action == "waves")
    await face.until(
        lambda: any(s["controls"] == {"action": "waves"} for s in face.sent("avatar_state"))
    )

    assert face.reply(request) is None
    asked = face.command("get_state")
    await face.settle()
    state = face.reply(asked)
    assert state.to_wire_format()["data"]["controls"] == {"action": "waves"}


async def test_the_avatar_listens_while_the_user_talks(face: Harness[Face]) -> None:
    await face.start()
    face.command("user_speaking_state", state="speaking")
    await face.until(lambda: face.app.inputs[-1].kind == "listening")
    await face.until(lambda: any(s["state"] == "listening" for s in face.sent("avatar_state")))


async def test_a_model_failure_stops_the_session_and_says_why(face: Harness[Face]) -> None:
    await face.start()
    await face.until(lambda: bool(face.chunks))
    face.app.fail = RuntimeError("out of memory")
    await face.until(lambda: bool(face.sent("avatar_failed")))
    calls = len(face.app.inputs)
    await asyncio.sleep(0.15)

    assert face.sent("avatar_failed") == [{"reason": "RuntimeError: out of memory"}]
    assert face.flushes[-1] is True
    assert len(face.app.inputs) == calls


async def test_a_session_with_no_portrait_renders_nothing() -> None:
    harness = Harness(Face(), portrait=False)
    try:
        await harness.start()
        await harness.until(lambda: bool(harness.sent("avatar_failed")))

        assert harness.sent("avatar_failed")[0]["reason"].startswith("no_portrait")
        assert harness.app.inputs == []
    finally:
        await harness.stop()


async def test_the_starting_input_sets_the_portrait_of_the_first_call() -> None:
    harness = Harness(Face(), portrait=False)
    try:
        await harness.start(starting_input=True)
        harness.set_avatar(png(6, 4))
        harness.apply_starting_input()
        await harness.until(lambda: bool(harness.app.inputs))

        first = harness.app.inputs[0]
        assert first.portrait is not None
        assert first.portrait.shape == (4, 6, 3)
    finally:
        await harness.stop()


async def test_only_the_starting_input_sets_the_portrait() -> None:
    harness = Harness(Face())
    try:
        await harness.start(starting_input=True)
        from_client = harness.command("set_avatar", image={"upload_id": "u"})
        undecodable = harness.set_avatar(b"nope")
        not_an_image = harness.set_avatar(png(), mime_type="text/plain")
        accepted = harness.set_avatar(png())
        await harness.settle()

        assert harness.failure(from_client) == "not_allowed"
        assert harness.failure(undecodable) == "undecodable_image"
        assert harness.failure(not_an_image) == "unsupported_media"
        assert harness.reply(accepted) is None
    finally:
        await harness.stop()


async def test_a_new_session_starts_over_with_its_portrait_and_call_count(
    face: Harness[Face],
) -> None:
    from reactor_runtime.core.model import SessionStarted

    await face.start()
    await face.until(lambda: len(face.app.inputs) > 2)

    face.end_session()
    face.post(SessionStarted("t", stepped=False, starting_input=False))
    await face.settle()
    await face.until(lambda: face.app.inputs[-1].call == 0)

    first = face.app.inputs[-1]
    assert first.portrait is not None


async def test_a_short_call_gives_its_unshown_speech_to_the_next(face: Harness[Face]) -> None:
    await face.start()
    await face.until(lambda: bool(face.chunks))
    face.app.frames = 3

    face.speak("reply", 0.2)
    await face.until(lambda: bool(face.sent("playback_finished")))

    assert int((face.audio() == 1000).sum()) == round(0.2 * SPEECH_RATE)


async def test_speech_reaches_the_model_at_its_own_rate() -> None:
    class Sixteen(Face):
        sample_rate = 16_000
        lookahead = True

    harness = Harness(Sixteen())
    try:
        await harness.start()
        harness.speak("reply", 0.3)
        await harness.until(lambda: len(speech_calls(harness.app)) >= 2)

        first = speech_calls(harness.app)[0]
        assert first.audio.shape == (5 * 16_000 // 50,)
        assert first.next_audio is not None
        assert first.next_audio.shape == first.audio.shape
    finally:
        await harness.stop()


async def test_a_model_adds_controls_of_its_own() -> None:
    harness = Harness(Prompted())
    try:
        await harness.start()
        harness.command("set_prompt", prompt="calm")
        await harness.until(
            lambda: getattr(harness.app.inputs[-1].controls, "prompt", "") == "calm"
        )
    finally:
        await harness.stop()


def test_the_output_must_be_frames_the_class_can_play() -> None:
    from reactor_runtime.apps.avatar.app import _checked_frames

    with pytest.raises(TypeError):
        _checked_frames(np.zeros((1, 2, 2, 3), np.uint8), 5)
    with pytest.raises(ValueError, match="uint8"):
        _checked_frames(AvatarOutput(frames=np.zeros((1, 2, 2, 3), np.float32)), 5)
    with pytest.raises(ValueError, match="frames_per_call"):
        _checked_frames(AvatarOutput(frames=np.zeros((6, 2, 2, 3), np.uint8)), 5)
