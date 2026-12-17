"""ReactorAvatarApp with a model that returns each call's frames, and their audio, later."""

from __future__ import annotations

import threading
import time
from collections.abc import AsyncIterator

import numpy as np
import pytest
from tests.unit.apps.avatar.avatar_harness import Face, Harness

from reactor_runtime.apps.avatar import AvatarInput, AvatarOutput
from reactor_runtime.apps.avatar.contract import MAX_DELAY_CALLS, SPEECH_RATE


class Pipelined(Face):
    """Returns each call's frames, numbered by that call, with the next call, as a pipeline does."""

    def load(self, config_path: object) -> None:
        super().load(None)  # type: ignore[arg-type]
        self.previous: AvatarInput | None = None
        self.wrong_audio = False

    def generate(self, input: AvatarInput) -> AvatarOutput:
        self.inputs.append(input)
        previous, self.previous = self.previous, input
        if previous is None or input.portrait is not None:
            return AvatarOutput(frames=np.zeros((0, 8, 8, 3), np.uint8), audio=input.audio[:0])
        audio = previous.audio + 1 if self.wrong_audio else previous.audio
        frames = np.full((self.chunk_frames, 8, 8, 3), previous.call % 256, dtype=np.uint8)
        return AvatarOutput(frames=frames, audio=audio)


@pytest.fixture
async def pipelined() -> AsyncIterator[Harness[Pipelined]]:
    harness = Harness(Pipelined())
    await harness.start()
    yield harness
    await harness.stop()


def chunk_audio(harness: Harness[Pipelined]) -> list[tuple[int, np.ndarray]]:
    """Each emitted chunk's call number and speech."""
    return [
        (
            int(chunk.bundle.tracks["main_video"].data[0, 0, 0, 0]),
            chunk.bundle.tracks["main_audio"].data.reshape(-1),
        )
        for chunk in harness.chunks
    ]


async def test_opening_speech_can_replace_silence_without_advancing_playout() -> None:
    harness = Harness(Pipelined())
    # Freeze the clock. Two silent chunks fill the queue, and the first
    # speech call returns one more. Only the second call can replace them.
    harness.app._avatar.clock = lambda: 0.0
    try:
        await harness.start()
        await harness.until(lambda: len(harness.chunks) >= 2)
        harness.speak("reply", 0.3)
        await harness.until(lambda: bool(harness.sent("playback_started")))

        assert (harness.audio() == 1000).any()
        assert harness.flushes == [True]
    finally:
        await harness.stop()


async def test_frames_returned_later_play_with_the_speech_they_show(
    pipelined: Harness[Pipelined],
) -> None:
    pipelined.speak("reply", 0.25)
    await pipelined.until(lambda: bool(pipelined.sent("playback_finished")))

    speech = {i.call: i.audio for i in pipelined.app.inputs if i.kind == "speech"}
    played = [(call, audio) for call, audio in chunk_audio(pipelined) if (audio == 1000).any()]
    assert [call for call, _ in played] == sorted(speech)
    for call, audio in played:
        assert (audio == speech[call][: audio.size]).all()
    assert int((pipelined.audio() == 1000).sum()) == round(0.25 * SPEECH_RATE)
    assert pipelined.sent("playback_finished") == [
        {"playback_position": 0.25, "interrupted": False}
    ]


async def test_audio_that_is_not_the_earliest_due_fails_the_session(
    pipelined: Harness[Pipelined],
) -> None:
    pipelined.speak("reply", 0.3)
    await pipelined.until(lambda: bool(pipelined.sent("playback_started")))
    pipelined.app.wrong_audio = True

    await pipelined.until(lambda: bool(pipelined.sent("avatar_failed")))
    assert "not the audio of call" in pipelined.sent("avatar_failed")[0]["reason"]


async def test_frames_of_speech_an_interrupt_cut_are_dropped(pipelined: Harness[Pipelined]) -> None:
    pipelined.speak("long", 3.0, end=False)
    await pipelined.until(lambda: bool(pipelined.sent("playback_started")))

    pipelined.command("clear_buffer")
    await pipelined.settle()
    cut_at = len(pipelined.chunks)
    pipelined.speak("long", 0.5)
    pipelined.speak("next", 0.1, value=5)
    await pipelined.until(lambda: len(pipelined.sent("playback_finished")) == 2)

    after = [audio for _, audio in chunk_audio(pipelined)[cut_at:]]
    assert not any((audio == 1000).any() for audio in after)
    assert pipelined.sent("playback_finished")[1] == {
        "playback_position": 0.1,
        "interrupted": False,
    }


async def test_a_call_stopped_by_an_interrupt_is_dropped_while_earlier_frames_are_due() -> None:
    class StopsEarly(Pipelined):
        """Stops a speech call when interrupted and returns nothing, as on_interrupt allows."""

        def generate(self, input: AvatarInput) -> AvatarOutput:
            if self.hold is not None and input.kind == "speech":
                self.inputs.append(input)
                self.rendering.set()
                self.hold.wait(5)
                return AvatarOutput(frames=np.zeros((0, 8, 8, 3), np.uint8))
            return super().generate(input)

    harness = Harness(StopsEarly())
    try:
        await harness.start()
        await harness.until(lambda: bool(harness.chunks))
        harness.app.hold = threading.Event()
        harness.speak("cut", 1.0, end=False)
        await harness.until(harness.app.rendering.is_set)

        harness.command("clear_buffer")
        await harness.settle()
        harness.app.hold = None
        harness.speak("next", 0.1, value=5)
        await harness.until(
            lambda: (
                {"playback_position": 0.1, "interrupted": False}
                in harness.sent("playback_finished")
            )
        )

        assert harness.sent("avatar_failed") == []
        assert len(harness.app.interrupts) == 1
    finally:
        await harness.stop()


async def test_a_stepped_clip_waits_for_its_last_frames() -> None:
    harness = Harness(Pipelined())
    try:
        await harness.start(stepped=True)
        harness.step("r1", np.full(round(0.25 * SPEECH_RATE), 1000, dtype=np.int16))
        await harness.until(lambda: bool(harness.reports))

        (report,) = harness.reports
        assert report.bundle is not None
        video = report.bundle.tracks["main_video"].data
        audio = report.bundle.tracks["main_audio"].data.reshape(-1)
        assert video.shape[0] == 13
        assert int((audio == 1000).sum()) == round(0.25 * SPEECH_RATE)
        assert [int(f[0, 0, 0]) for f in video[::5]] == [0, 1, 2]
        assert [i.kind for i in harness.app.inputs] == ["speech"] * 3 + ["silent"]
    finally:
        await harness.stop()


async def test_a_stepped_clip_whose_frames_never_come_back_fails() -> None:
    class Holding(Pipelined):
        def generate(self, input: AvatarInput) -> AvatarOutput:
            self.inputs.append(input)
            return AvatarOutput(frames=np.zeros((0, 8, 8, 3), np.uint8), audio=input.audio[:0])

    harness = Harness(Holding())
    try:
        await harness.start(stepped=True)
        harness.step("r1", np.full(480, 1000, dtype=np.int16))
        await harness.until(lambda: bool(harness.reports))

        assert harness.reports[0].error is not None
        assert "did not come back" in harness.reports[0].error
        assert len(harness.app.inputs) == 1 + MAX_DELAY_CALLS
    finally:
        await harness.stop()


class SlowPipelined(Pipelined):
    """Takes a fixed time per call, as a real pipelined model does."""

    def generate(self, input: AvatarInput) -> AvatarOutput:
        time.sleep(0.03)
        return super().generate(input)


async def test_a_pipelined_model_is_paced_by_the_render_time_of_one_call() -> None:
    harness = Harness(SlowPipelined())
    await harness.start()
    try:
        harness.speak("reply", 3.0)
        await harness.until(lambda: len(harness.app.inputs) > 15)
        session = harness.app._avatar.session
        assert session is not None
        # 30 ms per call; the time from one call's start to the later call that
        # returns its frames would be at least two calls.
        assert 0.025 < session.planner.render_s < 0.06
    finally:
        await harness.stop()
