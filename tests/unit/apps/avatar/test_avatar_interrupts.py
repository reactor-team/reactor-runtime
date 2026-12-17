"""What an interrupt does with the frames already rendered, as on_interrupt() decides."""

from __future__ import annotations

import asyncio
import threading

import numpy as np
import pytest
from tests.unit.apps.avatar.avatar_harness import Face, Harness
from tests.unit.apps.avatar.test_avatar_pipelined import Pipelined

from reactor_runtime.apps.avatar import AvatarInput, AvatarInterrupt, AvatarOutput
from reactor_runtime.apps.avatar.contract import SPEECH_RATE
from reactor_runtime.core.model import SessionStarted


class FinishesTheWords(Face):
    """Flushes nothing: the frames already rendered play out with their speech."""

    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        self.interrupts.append(interrupt)


class CutsTheSound(Face):
    """Flushes only the sound: the frames already rendered play out silent."""

    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        self.interrupts.append(interrupt)
        self.output.flush(tracks=["main_audio"])


class CutsThePicture(Face):
    """Flushes only the picture; the class flushes the sound with it."""

    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        self.output.flush(tracks=["main_video"])


class Raises(Face):
    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        raise RuntimeError("broken hook")


class PipelinedFinishesTheWords(Pipelined):
    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        self.interrupts.append(interrupt)


class PipelinedCutsTheSound(Pipelined):
    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        self.interrupts.append(interrupt)
        self.output.flush(tracks=["main_audio"])


class FinishesThenCutsTheSound(Face):
    """Flushes nothing on the first interrupt, and only the sound on every later one."""

    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        self.interrupts.append(interrupt)
        if len(self.interrupts) > 1:
            self.output.flush(tracks=["main_audio"])


def reports[AppT: Face](harness: Harness[AppT]) -> list[str]:
    """The playback reports broadcast, in order."""
    return [m.name for m in harness.broadcasts if m.name.startswith("playback_")]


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
    flushed = len(harness.flushed_tracks)
    harness.command("clear_buffer")
    await harness.settle()
    harness.app.hold = None
    hold.set()
    return rendering, before, flushed


async def test_the_default_drops_the_frames_and_stops_the_rendering_call() -> None:
    harness = Harness(Face())
    await harness.start()
    try:
        rendering, _, flushed = await interrupt_mid_render(harness)
        shown = len(harness.chunks)
        harness.speak("next", 0.1, value=5)
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)

        assert [i.call for i in harness.app.interrupts] == [rendering.call]
        assert harness.flushed_tracks[flushed] is None
        assert harness.flushes[flushed] is True
        assert rendering.call % 256 not in [call for call, _ in chunks(harness)[shown:]]
    finally:
        await harness.stop()


async def test_no_flush_finishes_the_words_already_rendered() -> None:
    harness = Harness(FinishesTheWords())
    await harness.start()
    try:
        rendering, _, flushed = await interrupt_mid_render(harness)
        await harness.until(lambda: rendering.call % 256 in harness.frames())

        # The hook is told which call was rendering; nothing queued is dropped,
        # and that call's frames play with their speech.
        assert [cut.call for cut in harness.app.interrupts] == [rendering.call]
        assert harness.flushed_tracks[flushed:] == []
        tail = [audio for call, audio in chunks(harness) if call == rendering.call % 256]
        assert tail
        assert (tail[0] == 1000).all()

        # The cut reply reports, once its frames have played, where its sound
        # stopped: all the speech they showed.
        await harness.until(lambda: bool(harness.sent("playback_finished")))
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
        session = harness.app._avatar.session
        assert session is not None
        assert (session.tails, session.held_reports) == ([], [])
    finally:
        await harness.stop()


async def test_a_flush_of_the_sound_plays_the_frames_silent() -> None:
    harness = Harness(CutsTheSound())
    await harness.start()
    try:
        rendering, before, flushed = await interrupt_mid_render(harness)
        await harness.until(lambda: rendering.call % 256 in harness.frames())

        # Only the sound was flushed, and the rendering call's frames play, silent.
        assert harness.flushed_tracks[flushed:] == [frozenset({"main_audio"})]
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


async def test_a_flush_of_the_picture_flushes_the_sound_with_it() -> None:
    harness = Harness(CutsThePicture())
    await harness.start()
    try:
        _, _, flushed = await interrupt_mid_render(harness)

        assert harness.flushed_tracks[flushed:] == [
            frozenset({"main_video"}),
            frozenset({"main_audio"}),
        ]
        (cut,) = harness.sent("playback_finished")
        assert cut["interrupted"] is True
    finally:
        await harness.stop()


async def test_a_hook_that_raises_flushes_the_output() -> None:
    harness = Harness(Raises())
    await harness.start()
    try:
        _, _, flushed = await interrupt_mid_render(harness)
        harness.speak("next", 0.1, value=5)
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)

        assert harness.flushed_tracks[flushed] is None
        assert not harness.sent("avatar_failed")
    finally:
        await harness.stop()


async def test_an_interrupt_with_no_speech_rendering_names_no_call() -> None:
    harness = Harness(FinishesTheWords())
    await harness.start()
    try:
        # Less than a call's worth of an open reply: nothing of it is rendered yet.
        harness.speak("short", 0.05, end=False)
        await harness.settle()

        harness.command("clear_buffer")
        await harness.until(lambda: bool(harness.sent("playback_finished")))

        assert [cut.call for cut in harness.app.interrupts] == [None]
        assert harness.sent("playback_finished") == [
            {"playback_position": 0.0, "interrupted": True}
        ]
    finally:
        await harness.stop()


async def test_a_pipelined_model_plays_the_frames_still_due_with_their_speech() -> None:
    harness = Harness(PipelinedFinishesTheWords())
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


async def test_no_flush_reports_the_speech_the_frames_actually_show() -> None:
    harness = Harness(FinishesTheWords())
    await harness.start()
    try:
        harness.speak("long", 3.0, end=False)
        await harness.until(lambda: bool(harness.sent("playback_started")))
        hold = threading.Event()
        harness.app.hold = hold
        harness.app.rendering.clear()
        await harness.until(harness.app.rendering.is_set)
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


async def test_a_session_ending_before_the_frames_land_drops_them() -> None:
    harness = Harness(FinishesTheWords())
    await harness.start()
    try:
        harness.speak("long", 3.0, end=False)
        await harness.until(lambda: bool(harness.sent("playback_started")))
        hold = threading.Event()
        harness.app.hold = hold
        harness.app.rendering.clear()
        await harness.until(harness.app.rendering.is_set)
        rendering = harness.app.inputs[-1]
        harness.command("clear_buffer")
        await harness.settle()
        first = harness.session

        harness.end_session()
        await harness.settle()
        harness.app.hold = None
        hold.set()
        harness.post(SessionStarted("s2", stepped=False, starting_input=False))
        await harness.until(lambda: harness.session == first + 1)
        harness.connect()
        handed = len(harness.chunks)
        await harness.until(lambda: len(harness.chunks) > handed)

        # Nothing of the old session plays in the new one.
        assert all(c.session == first + 1 for c in harness.chunks[handed:])
        assert rendering.call % 256 not in [
            int(c.bundle.tracks["main_video"].data[0, 0, 0, 0]) for c in harness.chunks[handed:]
        ]
    finally:
        await harness.stop()


class HoldsTheFirstSpeech(FinishesTheWords):
    """Holds each speech call until released, and flushes nothing on an interrupt."""

    speech_hold: threading.Event | None = None

    def generate(self, input: AvatarInput) -> AvatarOutput:
        if input.kind == "speech" and self.speech_hold is not None:
            self.rendering.set()
            self.speech_hold.wait(5)
        return super().generate(input)


async def test_a_reply_with_no_frame_played_yet_is_dropped_whatever_the_hook_flushes() -> None:
    # Nothing of the reply has been heard, so its first call must not start
    # the face speaking after clear_buffer, even with no flush.
    harness = Harness(HoldsTheFirstSpeech())
    await harness.start()
    try:
        hold = threading.Event()
        harness.app.speech_hold = hold
        harness.app.rendering.clear()
        harness.speak("first", 1.0, end=False)
        await harness.until(harness.app.rendering.is_set)
        harness.command("clear_buffer")
        await harness.until(lambda: bool(harness.sent("playback_finished")))
        harness.app.speech_hold = None
        hold.set()
        harness.speak("next", 0.1, value=5)
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)

        assert harness.sent("playback_finished")[0] == {
            "playback_position": 0.0,
            "interrupted": True,
        }
        assert not (harness.audio() == 1000).any()
        # The hook was told which call was rendering, whose result is then dropped.
        (cut,) = harness.app.interrupts
        assert cut.call is not None
    finally:
        await harness.stop()


async def test_the_default_flush_ends_speaking_on_screen_at_once() -> None:
    harness = Harness(Face())
    await harness.start()
    try:
        harness.speak("long", 3.0, end=False)
        await harness.until(lambda: harness.app._avatar.state_message().state == "speaking")

        harness.command("clear_buffer")

        await harness.until(
            lambda: harness.app._avatar.state_message().state != "speaking", within=0.2
        )
    finally:
        await harness.stop()


async def test_a_second_interrupt_with_nothing_left_to_cut_runs_no_hook() -> None:
    harness = Harness(Face())
    await harness.start()
    try:
        rendering, _, _ = await interrupt_mid_render(harness)
        harness.app.hold = threading.Event()  # the next speech call stays in flight
        harness.command("clear_buffer")
        await harness.settle()
        harness.app.hold.set()

        # The first interrupt dropped everything: the second cuts nothing.
        assert [i.call for i in harness.app.interrupts] == [rendering.call]
        assert len(harness.sent("playback_finished")) == 1
    finally:
        await harness.stop()


async def test_a_later_interrupt_cuts_the_sound_of_frames_still_playing_out() -> None:
    harness = Harness(FinishesThenCutsTheSound())
    await harness.start()
    try:
        rendering, before, _ = await interrupt_mid_render(harness)
        # The first interrupt flushed nothing; the second, landing while those
        # frames still play, flushes the sound.
        harness.command("clear_buffer")
        await harness.until(lambda: bool(harness.sent("playback_finished")))

        (cut,) = harness.sent("playback_finished")
        assert cut["interrupted"] is True
        assert len(harness.app.interrupts) == 2
        assert harness.flushed_tracks[-1] == frozenset({"main_audio"})
        await harness.until(lambda: rendering.call % 256 in harness.frames())
        late = [audio for call, audio in chunks(harness)[before:] if call == rendering.call % 256]
        assert late
        assert not any((audio == 1000).any() for audio in late)
    finally:
        await harness.stop()


@pytest.mark.parametrize("forget_at_once", [False, True])
async def test_a_queued_reply_with_frames_in_playout_starts_and_finishes_in_order(
    forget_at_once: bool,
) -> None:
    harness = Harness(FinishesTheWords())
    await harness.start()
    try:
        session = harness.app._avatar.session
        assert session is not None
        if forget_at_once:
            # Ended replies are forgotten as soon as they need nothing more:
            # the cut replies whose frames still play must be kept anyway.
            session.replies._keep_s = 0.0
        harness.speak("first", 0.3)
        harness.speak("second", 1.0, value=5)

        def second_queued() -> bool:
            second = next((r for r in session.replies if r.id == "second"), None)
            return second is not None and bool(second.blocks)

        await harness.until(second_queued)
        harness.command("clear_buffer")
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)

        # Each reply cut with frames in playout starts before it finishes, and
        # the reports keep the replies' order.
        assert reports(harness) == [
            "playback_started",
            "playback_finished",
            "playback_started",
            "playback_finished",
        ]
        assert all(r["interrupted"] for r in harness.sent("playback_finished"))
    finally:
        await harness.stop()


async def test_the_next_reply_queues_behind_frames_playing_out_silent() -> None:
    harness = Harness(CutsTheSound())
    await harness.start()
    try:
        rendering, _, flushed = await interrupt_mid_render(harness)
        harness.speak("next", 0.1, value=5)
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)

        # Nothing cut the silent frames: the only flush is the hook's.
        assert harness.flushed_tracks[flushed:] == [frozenset({"main_audio"})]
        order = [call for call, _ in chunks(harness)]
        first_next = next(call for call, audio in chunks(harness) if (audio == 5).any())
        assert order.index(rendering.call % 256) < order.index(first_next)
    finally:
        await harness.stop()


async def test_a_pipelined_model_plays_the_frames_still_due_silent() -> None:
    harness = Harness(PipelinedCutsTheSound())
    await harness.start()
    try:
        harness.speak("long", 3.0, end=False)
        await harness.until(lambda: bool(harness.sent("playback_started")))
        harness.command("clear_buffer")
        await harness.settle()
        cut_at = len(harness.chunks)
        harness.speak("next", 0.1, value=5)
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)

        speech = {
            i.call for i in harness.app.inputs if i.kind == "speech" and (i.audio == 1000).any()
        }
        late = [(call, audio) for call, audio in chunks(harness)[cut_at:] if call in speech]
        assert late
        assert not any((audio == 1000).any() for _, audio in late)
        assert not harness.sent("avatar_failed")
    finally:
        await harness.stop()


async def test_no_report_of_an_ended_session_reaches_the_next_one() -> None:
    harness = Harness(FinishesTheWords())
    await harness.start()
    try:
        await interrupt_mid_render(harness)
        first = harness.session
        harness.end_session()
        harness.post(SessionStarted("s2", stepped=False, starting_input=False))
        await harness.until(lambda: harness.session == first + 1)
        reported = len(harness.sent("playback_finished"))
        harness.connect()
        await harness.until(lambda: len(harness.chunks) > 0)
        await asyncio.sleep(0.3)

        # The cut reply's report was held for frames that never played; it went
        # with its session.
        assert len(harness.sent("playback_finished")) == reported
    finally:
        await harness.stop()


async def test_the_next_reply_queues_behind_a_cut_call_that_lands_silent_late() -> None:
    harness = Harness(CutsTheSound())
    await harness.start()
    try:
        session = harness.app._avatar.session
        assert session is not None
        harness.speak("long", 3.0, end=False)
        await harness.until(lambda: bool(harness.sent("playback_started")))
        hold = threading.Event()
        harness.app.hold = hold
        harness.app.rendering.clear()
        await harness.until(harness.app.rendering.is_set)
        rendering = harness.app.inputs[-1]
        harness.command("clear_buffer")
        await harness.settle()
        flushed = len(harness.flushed_tracks)

        # The frames queued before the interrupt play out; only then does the
        # cut call land, silent, and a new reply arrive while it plays.
        clock = harness.app._avatar.clock
        await harness.until(lambda: session.planner.playout.lead(clock()) == 0.0)
        harness.app.hold = None
        hold.set()
        await harness.until(lambda: rendering.call % 256 in harness.frames())
        harness.speak("next", 0.1, value=5)
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)

        # Nothing cut the late silent frames: no flush after the hook's.
        assert harness.flushed_tracks[flushed:] == []
        order = [call for call, _ in chunks(harness)]
        first_next = next(call for call, audio in chunks(harness) if (audio == 5).any())
        assert order.index(rendering.call % 256) < order.index(first_next)
    finally:
        await harness.stop()


class StopsEarly(Face):
    """Stops the call an interrupt cut, returning no frames, and flushes as told."""

    flushes_sound = True

    def load(self, config_path: object) -> None:
        super().load(None)  # type: ignore[arg-type]
        self.stop_next = False

    def generate(self, input: AvatarInput) -> AvatarOutput:
        out = super().generate(input)
        if self.stop_next and input.kind == "speech":
            self.stop_next = False
            return AvatarOutput(frames=out.frames[:0])
        return out

    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        self.interrupts.append(interrupt)
        self.stop_next = interrupt.call is not None
        if self.flushes_sound:
            self.output.flush(tracks=["main_audio"])
        if self.hold is not None:
            self.hold.set()


@pytest.mark.parametrize("flushes_sound", [True, False])
async def test_a_cut_call_stopped_early_while_its_frames_are_kept_ends_cleanly(
    flushes_sound: bool,
) -> None:
    app = StopsEarly()
    app.flushes_sound = flushes_sound
    harness = Harness(app)
    await harness.start()
    try:
        await interrupt_mid_render(harness)
        harness.speak("next", 0.1, value=5)
        await harness.until(lambda: len(harness.sent("playback_finished")) == 2)

        # The model kept the frames already queued and stopped the call in
        # flight: the session goes on, and the cut reply reports what played.
        assert not harness.sent("avatar_failed")
        (cut, after) = harness.sent("playback_finished")
        assert cut["interrupted"] is True
        assert after == {"playback_position": 0.1, "interrupted": False}
    finally:
        await harness.stop()
