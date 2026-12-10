"""ReactorAvatarApp in a stepped session: a speech clip in, the video of it out."""

from __future__ import annotations

from collections.abc import AsyncIterator

import numpy as np
import pytest
from tests.unit.apps.avatar.avatar_harness import Face, Harness

from reactor_runtime.apps.avatar.contract import SPEECH_RATE


@pytest.fixture
async def stepped() -> AsyncIterator[Harness[Face]]:
    harness = Harness(Face())
    await harness.start(stepped=True)
    yield harness
    await harness.stop()


def clip(seconds: float, value: int = 1000) -> np.ndarray:
    return np.full(round(seconds * SPEECH_RATE), value, dtype=np.int16)


async def test_a_request_returns_the_video_of_its_whole_clip(stepped: Harness[Face]) -> None:
    stepped.step("r1", clip(0.25))
    await stepped.until(lambda: bool(stepped.reports))

    (report,) = stepped.reports
    assert report.bundle is not None
    video = report.bundle.tracks["main_video"].data
    audio = report.bundle.tracks["main_audio"].data.reshape(-1)
    assert video.shape[0] == 13  # 12.5 frames of speech, to the whole frame
    assert audio.size == 13 * 480
    assert int((audio == 1000).sum()) == round(0.25 * SPEECH_RATE)
    assert report.data == b'{"frames":13,"seconds":0.26}'
    assert [i.kind for i in stepped.app.inputs] == ["speech"] * 3
    assert stepped.app.inputs[0].portrait is not None
    assert stepped.chunks == []


async def test_a_short_first_call_hands_its_speech_to_the_next(stepped: Harness[Face]) -> None:
    stepped.app.frames = 3
    stepped.step("r1", clip(0.1))
    await stepped.until(lambda: bool(stepped.reports))

    (report,) = stepped.reports
    assert report.bundle is not None
    assert report.bundle.tracks["main_video"].data.shape[0] == 5  # three, then the two left
    assert report.bundle.tracks["main_audio"].data.size == 5 * 480
    assert len(stepped.app.inputs) == 2


async def test_a_second_request_continues_the_session(stepped: Harness[Face]) -> None:
    stepped.step("r1", clip(0.1))
    await stepped.until(lambda: len(stepped.reports) == 1)
    stepped.step("r2", clip(0.1))
    await stepped.until(lambda: len(stepped.reports) == 2)

    assert [i.call for i in stepped.app.inputs] == [0, 1]
    assert stepped.app.inputs[1].portrait is None


async def test_a_request_with_no_speech_is_refused(stepped: Harness[Face]) -> None:
    stepped.step("r1", None)
    await stepped.until(lambda: bool(stepped.refusals))

    assert "agent_audio holds no speech" in stepped.refusals[0].reason
    assert stepped.reports == []


async def test_a_model_failure_fails_the_step_and_the_session(stepped: Harness[Face]) -> None:
    stepped.app.fail = RuntimeError("bad clip")
    stepped.step("r1", clip(0.1))
    await stepped.until(lambda: bool(stepped.reports))
    stepped.app.fail = None
    stepped.step("r2", clip(0.1))
    await stepped.until(lambda: bool(stepped.refusals))

    assert stepped.reports[0].error == "RuntimeError: bad clip"
    assert stepped.sent("avatar_failed") == [{"reason": "RuntimeError: bad clip"}]
    assert True in stepped.flushes
    assert "failed earlier" in stepped.refusals[0].reason
    assert len(stepped.reports) == 1


async def test_a_session_with_no_portrait_refuses_the_request() -> None:
    harness = Harness(Face(), portrait=False)
    try:
        await harness.start(stepped=True)
        harness.step("r1", clip(0.1))
        await harness.until(lambda: bool(harness.refusals))

        assert harness.refusals[0].reason.startswith("no portrait")
    finally:
        await harness.stop()
