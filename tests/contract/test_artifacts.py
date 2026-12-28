"""Lock the artifacts surface: the artifact_submitted fact.

A consumer that collects what a model saves follows ``artifact_submitted`` on
``/events``, which names each artifact by the session's own id and its path.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
from contract_helpers import (
    Harness,
    JournalReader,
    SteppingOutput,
    SteppingState,
    running_runtime,
)

from reactor_runtime import Artifact, Output, ReactorApp, StepOutcome, session_ended

_SESSION_ID = "5b6c7d8e-0000-4000-8000-0000000000bb"


class ClipModel(ReactorApp):
    """A model on the default step loop that saves a clip with every step."""

    state: SteppingState

    def load(self, config_path: Path | None) -> None:
        self.steps = 0

    def generate(self, input: SteppingState) -> SteppingOutput:
        return SteppingOutput(frames=np.zeros((2, 2, 3), dtype=np.uint8))

    async def process_output(self, outcome: StepOutcome) -> Output | None:
        self.steps += 1
        art = Artifact.create(f"clips/{self.steps}")
        await art.add(b"0123456789", name="clip.mp4")
        await art.add(b'{"frames": 1}', name="meta/info.json")
        await art.submit(metadata={"step": self.steps})
        return outcome.to_output()

    @session_ended
    async def save_summary(self) -> None:
        art = Artifact.create("summary")
        await art.add(b"done", name="summary.txt")
        await art.submit()


async def _until_the_session_ended(harness: Harness) -> list[dict[str, Any]]:
    """Run a two-step session, and return every fact up to the one its end hook causes."""
    journal = JournalReader(harness.runner)
    seen: list[dict[str, Any]] = []
    try:
        response = await harness.client.post(
            "/start_session", json={"session_id": _SESSION_ID, "steps": 2}
        )
        assert response.status_code == 200
        while not seen or seen[-1]["detail"].get("path") != "summary":
            seen.append(await journal.next())
    finally:
        await journal.aclose()
    return seen


async def test_each_submitted_artifact_is_announced_with_its_session_path_and_files() -> None:
    async with running_runtime(model_cls=ClipModel) as harness:
        seen = await _until_the_session_ended(harness)

    submitted = [fact for fact in seen if fact["event"] == "artifact_submitted"]
    # The model can finish one more step before the session's end reaches it.
    assert [fact["detail"] for fact in (*submitted[:2], submitted[-1])] == [
        {
            "session_id": _SESSION_ID,
            "path": "clips/1",
            "files": ["clip.mp4", "meta/info.json"],
        },
        {
            "session_id": _SESSION_ID,
            "path": "clips/2",
            "files": ["clip.mp4", "meta/info.json"],
        },
        {"session_id": _SESSION_ID, "path": "summary", "files": ["summary.txt"]},
    ]
    # A step's artifact is announced before the step is, and the session's state
    # never moves for one.
    names = [fact["event"] for fact in seen]
    assert names.index("artifact_submitted") < names.index("step_completed")
    assert all(fact["from"] == fact["to"] for fact in submitted)


async def test_shutting_down_leaves_no_file_behind() -> None:
    async with running_runtime(model_cls=ClipModel) as harness:
        await _until_the_session_ended(harness)
        root = harness.runner.artifact_store.root
        assert root is not None
        assert any(root.iterdir())

    assert not await asyncio.to_thread(root.exists)
