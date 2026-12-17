"""ReactorAvatarApp as a split's application half: its calls go to the model server."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest
from tests.unit.apps.avatar.avatar_harness import Harness

from reactor_runtime.apps.avatar import AvatarInput, AvatarInterrupt, AvatarOutput, ReactorAvatarApp
from reactor_runtime.model_server.client import ModelClient
from reactor_runtime.model_server.config import SOCKET_ENV
from reactor_runtime.model_server.errors import StepTimedOut


class Remote(ReactorAvatarApp):
    """Only its settings: the model half runs in the model server."""

    fps = 50
    chunk_frames = 5


class FakeClient:
    """Stands in for a ModelClient, recording what the application sends it."""

    def __init__(self) -> None:
        self.steps: list[AvatarInput] = []
        self.signals: list[Any] = []
        self.resets: list[str | None] = []

    def step(self, request: AvatarInput, *, timeout: float | None = None) -> AvatarOutput:
        self.steps.append(request)
        return AvatarOutput(frames=np.zeros((5, 4, 4, 3), dtype=np.uint8))

    def signal(self, signal: Any) -> None:
        self.signals.append(signal)

    def reset(self, *, session_id: str | None = None, timeout: float | None = None) -> int:
        self.resets.append(session_id)
        return 1


def test_without_a_model_server_the_application_half_does_not_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(SOCKET_ENV, raising=False)

    with pytest.raises(RuntimeError, match=r"runtime\.model_server"):
        Remote().load(None)


def test_with_a_model_server_load_connects_to_it(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeClient()
    monkeypatch.setenv(SOCKET_ENV, "/tmp/model.sock")
    monkeypatch.setattr(
        "reactor_runtime.apps.avatar.loop.ModelClient.connect", lambda **kwargs: client
    )
    app = Remote()

    app.load(None)

    assert app._avatar.client is client


async def test_calls_interrupts_and_session_starts_go_to_the_model_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient()
    monkeypatch.setattr(Remote, "load", lambda self, config_path: None)
    harness = Harness(Remote())
    harness.app._avatar.client = cast(ModelClient[AvatarInput, AvatarOutput], client)
    try:
        await harness.start()
        await harness.until(lambda: bool(harness.chunks))
        harness.app.on_interrupt(AvatarInterrupt(call=3))
        harness.app.on_interrupt(AvatarInterrupt(call=None))

        assert client.resets == ["s"]
        assert client.steps[0].call == 0
        # An interrupt with no call rendering has nothing for the model server to stop.
        assert client.signals == [AvatarInterrupt(call=3)]
        assert harness.flushes[-2:] == [True, True]
    finally:
        await harness.stop()


class SilentClient(FakeClient):
    """A model server that never answers a reset."""

    def reset(self, *, session_id: str | None = None, timeout: float | None = None) -> int:
        raise StepTimedOut("the model server did not answer the reset")


async def test_a_reset_the_model_server_does_not_answer_crashes_the_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Remote, "load", lambda self, config_path: None)
    harness = Harness(Remote())
    harness.app._avatar.client = cast(ModelClient[AvatarInput, AvatarOutput], SilentClient())
    crashes: list[BaseException] = []
    monkeypatch.setattr(harness.app, "crash", crashes.append)
    try:
        await harness.start()
        await harness.until(lambda: bool(crashes))

        assert isinstance(crashes[0], StepTimedOut)
        inbound = harness.tasks[0]
        assert not inbound.done()
    finally:
        await harness.stop()
