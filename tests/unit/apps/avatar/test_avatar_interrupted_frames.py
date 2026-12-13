"""What clear_buffer does with the frames already rendered of the reply it cuts."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from tests.unit.apps.avatar.avatar_harness import Face, Harness
from tests.unit.apps.avatar.test_avatar_pipelined import Pipelined

from reactor_runtime.apps.avatar import AvatarInput
from reactor_runtime.apps.avatar.contract import SPEECH_RATE
from reactor_runtime.core.model import SessionStarted
from reactor_runtime.core.values import MediaChunk


class PlaySilent(Face):
    interrupted_frames = "play_silent"


class PlayWithSpeech(Face):
    interrupted_frames = "play_with_speech"


class PipelinedWithSpeech(Pipelined):
    interrupted_frames = "play_with_speech"


def chunks[AppT: Face](harness: Harness[AppT]) -> list[tuple[int, np.ndarray]]:
    """Each emitted chunk's call number and speech, in order."""
    return [
        (
            int(chunk.bundle.tracks["main_video"].data[0, 0, 0, 0]),
            chunk.bundle.tracks["main_audio"].data.reshape(-1),
        )
        for chunk in harness.chunks
    ]


async def interrupt_mid_render[AppT: Face](harness: Harness[AppT]) -> tuple[AvatarInput, int, int]:
    """Cut a long reply while one of its calls renders, then let the call finish.

    Returns:
        The call that was rendering, and how many chunks were emitted and how many
        flushes made before the cut.
    """
    harness.speak("long", 3.0, end=False)
    await harness.until(lambda: bool(harness.sent("playback_started")))
    hold = threading.Event()
    harness.app.hold = hold
    harness.app.rendering.clear()
    await harness.until(harness.app.rendering.is_set)
    rendering = harness.app.inputs[-1]
    assert rendering.kind == "speech"
    before = len(harness.chunks)
    flushed = len(harness.flushes)
    harness.command("clear_buffer")
    await harness.settle()
    harness.app.hold = None
    hold.set()
    return rendering, before, flushed


def test_the_default_drops_the_frames() -> None:
    assert Face.interrupted_frames == "drop"


async def test_play_with_speech_finishes_the_words_already_rendered() -> None:
    harness = Harness(PlayWithSpeech())
    await harness.start()
    try:
        rendering, _, flushed = await interrupt_mid_render(harness)
        await harness.until(lambda: rendering.call % 256 in harness.frames())

        # The call rendering when the interrupt came is not stopped, nothing
        # queued is dropped, and its frames play with their speech.
        assert harness.app.interrupts == []
        assert harness.flushes[flushed:] == []
        tail = [audio for call, audio in chunks(harness) if call == rendering.call % 256]
        assert tail
        assert (tail[0] == 1000).all()

        # The cut reply reports where its sound stops: all the speech that plays.
        (cut,) = harness.sent("playback_finished")
        assert cut["interrupted"] is True
        played = int((harness.audio() == 1000).sum())
        assert cut["playback_position"] == round(played / SPEECH_RATE, 3)

        # The next reply plays after the tail, and the cut reply sends no more.
        harness.speak("long", 0.5)
        harness.speak("next", 0.1, value=5)
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)
        assert harness.sent("playback_finished")[1] == {
            "playback_position": 0.1,
            "interrupted": False,
        }
        order = [call for call, audio in chunks(harness) if (audio == 5).any()]
        assert order
        assert min(order) > rendering.call % 256
        assert int((harness.audio() == 1000).sum()) == played
    finally:
        await harness.stop()


async def test_play_silent_plays_the_frames_with_the_sound_cut() -> None:
    harness = Harness(PlaySilent())
    await harness.start()
    try:
        rendering, before, flushed = await interrupt_mid_render(harness)
        await harness.until(lambda: rendering.call % 256 in harness.frames())

        # The call rendering is not stopped and its frames play, silent; what
        # was queued is handed over again, silent: one flush at the cut, one before that.
        assert harness.app.interrupts == []
        assert harness.flushes[flushed:] == [True, True]
        after = chunks(harness)[before:]
        assert any(call == rendering.call % 256 for call, _ in after)
        assert not any((audio == 1000).any() for _, audio in after)

        (cut,) = harness.sent("playback_finished")
        assert cut["interrupted"] is True
        assert 0 < cut["playback_position"] < 3.0
        await harness.until(
            lambda: harness.app._avatar.state_message().state != "speaking", within=1.0
        )
    finally:
        await harness.stop()


async def test_drop_stops_the_rendering_call_and_drops_its_frames() -> None:
    harness = Harness(Face())
    await harness.start()
    try:
        rendering, _, flushed = await interrupt_mid_render(harness)
        shown = len(harness.chunks)
        harness.speak("next", 0.1, value=5)
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)

        assert [i.call for i in harness.app.interrupts] == [rendering.call]
        assert harness.flushes[flushed] is True
        assert rendering.call % 256 not in [call for call, _ in chunks(harness)[shown:]]
    finally:
        await harness.stop()


async def test_a_pipelined_model_plays_the_frames_still_due_with_their_speech() -> None:
    harness = Harness(PipelinedWithSpeech())
    await harness.start()
    try:
        harness.speak("long", 3.0, end=False)
        await harness.until(lambda: bool(harness.sent("playback_started")))
        harness.command("clear_buffer")
        await harness.settle()
        cut_at = len(harness.chunks)
        harness.speak("long", 0.5)
        harness.speak("next", 0.1, value=5)
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)

        # The call whose frames were still with the model when the interrupt
        # came lands after it, with the speech it shows.
        speech = {i.call: i.audio for i in harness.app.inputs if i.kind == "speech"}
        late = [(call, audio) for call, audio in chunks(harness)[cut_at:] if (audio == 1000).any()]
        assert late
        for call, audio in late:
            assert (audio == speech[call][: audio.size]).all()
        assert not harness.sent("avatar_failed")

        cut = harness.sent("playback_finished")[0]
        assert cut["interrupted"] is True
        played = int((harness.audio() == 1000).sum())
        assert cut["playback_position"] == round(played / SPEECH_RATE, 3)
    finally:
        await harness.stop()


async def test_a_session_ending_while_the_frames_are_handed_over_again_drops_the_rest() -> None:
    harness = Harness(PlaySilent())
    await harness.start()
    try:
        harness.speak("long", 3.0, end=False)
        await harness.until(lambda: bool(harness.sent("playback_started")))
        first = harness.session

        # Hold the output while the interrupt hands the queued frames over again.
        release, blocked = threading.Event(), threading.Event()
        sink = harness.app._out_media
        assert sink is not None

        def slow(chunk: MediaChunk) -> None:
            if not release.is_set():
                blocked.set()
                release.wait(5)
            sink(chunk)

        harness.app._out_media = slow
        harness.command("clear_buffer")
        await harness.until(blocked.is_set)

        harness.end_session()
        harness.post(SessionStarted("s2", stepped=False, starting_input=False))
        await harness.until(lambda: harness.session == first + 1)
        harness.connect()
        handed = len(harness.chunks)
        release.set()
        await harness.until(lambda: len(harness.chunks) > handed + 1)
        await harness.settle()

        # Of the old session's frames handed over again, only the chunk already
        # in flight when the session ended goes out; the rest are dropped.
        old = [c for c in harness.chunks[handed:] if c.session == first]
        assert len(old) <= 1
        assert any(c.session == first + 1 for c in harness.chunks[handed:])
    finally:
        await harness.stop()


@pytest.mark.parametrize("value", ["hold", "silence", "speech", True])
def test_an_unknown_setting_is_refused_at_definition(value: object) -> None:
    with pytest.raises(TypeError, match="interrupted_frames"):
        type("Bad", (Face,), {"interrupted_frames": value})


@pytest.mark.parametrize("value", [0, -0.1, "0.2", True])
def test_a_minimum_queue_that_is_not_a_positive_number_is_refused(value: object) -> None:
    with pytest.raises(TypeError, match="min_queued_video_s"):
        type("Bad", (Face,), {"min_queued_video_s": value})


def test_the_minimum_queue_reaches_the_planner() -> None:
    class Close(Face):
        min_queued_video_s = 0.15

    assert Close()._avatar.pacing.speech_margin == 0.15
    assert Face()._avatar.pacing.speech_margin == Face.chunk_frames / Face.fps


async def test_play_with_speech_reports_the_speech_its_tail_actually_shows() -> None:
    harness = Harness(PlayWithSpeech())
    await harness.start()
    try:
        harness.speak("long", 3.0, end=False)
        await harness.until(lambda: bool(harness.sent("playback_started")))
        hold = threading.Event()
        harness.app.hold = hold
        harness.app.rendering.clear()
        await harness.until(harness.app.rendering.is_set)
        rendering = harness.app.inputs[-1]
        assert rendering.kind == "speech"
        harness.command("clear_buffer")
        await harness.settle()
        # The call rendering when the interrupt came returns fewer frames than
        # its speech fills, as generate() may: the rest of its speech never plays.
        harness.app.frames = 2
        harness.app.hold = None
        hold.set()
        await harness.until(lambda: bool(harness.sent("playback_finished")))

        (cut,) = harness.sent("playback_finished")
        assert cut["interrupted"] is True
        played = int((harness.audio() == 1000).sum())
        assert cut["playback_position"] == round(played / SPEECH_RATE, 3)
    finally:
        await harness.stop()
