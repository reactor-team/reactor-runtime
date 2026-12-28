"""Lock the artifacts surface: the artifact_submitted fact and the /artifacts routes.

A consumer that collects what a model saves follows ``artifact_submitted`` on
``/events``, which names each artifact by the session's own id and its path, and
fetches the artifact's record and files from that address. A client that does not
follow the stream lists them. They stay readable after the session ends.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from contract_helpers import (
    Harness,
    JournalReader,
    SteppingOutput,
    SteppingState,
    running_runtime,
)

from reactor_runtime import Artifact, Output, ReactorApp, StepOutcome, session_ended
from reactor_runtime.artifacts import HeldFile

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


async def test_a_submitted_artifact_is_listed_described_and_downloaded() -> None:
    async with running_runtime(model_cls=ClipModel) as harness:
        seen = await _until_the_session_ended(harness)
        get = harness.client.get
        artifacts = f"/sessions/{_SESSION_ID}/artifacts"

        listed = await get(artifacts)
        assert listed.status_code == 200
        first, *_, last = listed.json()["artifacts"]
        assert set(first) == {"path", "submitted_at", "size", "metadata"}
        assert (first["path"], first["size"], first["metadata"]) == ("clips/1", 23, {"step": 1})
        assert last["path"] == "summary"

        # The event is enough to fetch everything an artifact holds.
        detail = next(fact["detail"] for fact in seen if fact["event"] == "artifact_submitted")
        record = await get(f"/sessions/{detail['session_id']}/artifacts/{detail['path']}")
        assert record.status_code == 200
        assert record.headers["content-type"] == "application/json"
        assert record.json() == {
            **first,
            "session_id": _SESSION_ID,
            "files": [
                {"name": "clip.mp4", "content_type": "video/mp4", "size": 10},
                {"name": "meta/info.json", "content_type": "application/json", "size": 13},
            ],
        }
        bodies = {name: await get(f"{artifacts}/clips/1/{name}") for name in detail["files"]}
        assert {name: body.content for name, body in bodies.items()} == {
            "clip.mp4": b"0123456789",
            "meta/info.json": b'{"frames": 1}',
        }
        clip = bodies["clip.mp4"]
        assert clip.headers["content-type"] == "video/mp4"
        assert clip.headers["content-length"] == "10"


async def test_part_of_a_file_can_be_downloaded() -> None:
    async with running_runtime(model_cls=ClipModel) as harness:
        await _until_the_session_ended(harness)
        clip = f"/sessions/{_SESSION_ID}/artifacts/clips/1/clip.mp4"

        part = await harness.client.get(clip, headers={"range": "bytes=2-5"})
        assert part.status_code == 206
        assert part.content == b"2345"
        assert part.headers["content-range"] == "bytes 2-5/10"

        past_the_end = await harness.client.get(clip, headers={"range": "bytes=10-"})
        assert past_the_end.status_code == 416


@pytest.mark.parametrize(
    ("headers", "status", "content"),
    [({}, 200, b"0123456789"), ({"range": "bytes=2-5"}, 206, b"2345")],
    ids=["whole", "part"],
)
async def test_a_download_is_whole_though_its_artifact_ages_out(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str], status: int, content: bytes
) -> None:
    async with running_runtime(model_cls=ClipModel) as harness:
        await _until_the_session_ended(harness)
        store = harness.runner.artifact_store
        hold = store.hold

        def hold_then_age_out(session_id: str, address: str) -> HeldFile | None:
            held = hold(session_id, address)
            store._reap_expired(float("inf"))
            return held

        monkeypatch.setattr(store, "hold", hold_then_age_out)
        clip = f"/sessions/{_SESSION_ID}/artifacts/clips/1/clip.mp4"
        served = await harness.client.get(clip, headers=headers)
        assert (served.status_code, served.content) == (status, content)

        assert (await harness.client.get(clip)).status_code == 404
        assert store.root is not None
        assert list(store.root.iterdir()) == []


async def test_what_is_not_there_is_a_404() -> None:
    async with running_runtime(model_cls=ClipModel) as harness:
        await _until_the_session_ended(harness)
        for path in (
            "/sessions/5b6c7d8e-0000-4000-8000-0000000000cc/artifacts",
            f"/sessions/{_SESSION_ID}/artifacts/clips",
            f"/sessions/{_SESSION_ID}/artifacts/clips/1/other.mp4",
            f"/sessions/{_SESSION_ID}/artifacts/clips/1/artifact.json",
            f"/sessions/{_SESSION_ID}/artifacts/clips/1/..%2F..%2Fsecret",
        ):
            assert (await harness.client.get(path)).status_code == 404, path


async def test_shutting_down_leaves_no_file_behind() -> None:
    async with running_runtime(model_cls=ClipModel) as harness:
        await _until_the_session_ended(harness)
        root = harness.runner.artifact_store.root
        assert root is not None
        assert any(root.iterdir())

    assert not await asyncio.to_thread(root.exists)
