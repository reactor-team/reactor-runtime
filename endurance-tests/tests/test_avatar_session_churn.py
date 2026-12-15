"""avatar_session_churn: sessions of a talking avatar, started and stopped, a client speaking."""

from __future__ import annotations

import importlib.util
import inspect
from collections.abc import Iterator

import pytest

# A runtime from before ReactorAvatarApp (runtime_ref) has nothing for this
# scenario to test. Only a missing package skips: one that fails to import is
# a broken runtime, and fails here. The parent package is checked first, since
# finding the avatar package imports it.
if any(
    importlib.util.find_spec(name) is None
    for name in ("reactor_runtime.apps", "reactor_runtime.apps.avatar")
):
    pytest.skip("this runtime has no avatar app", allow_module_level=True)
from endurance.churn import CycleOutcome, run_cycles
from endurance.harness import CLOSE_TIMEOUT_S, SUITE_DIR, AvatarClient, RuntimeProcess, gray_frame
from endurance.report import DEFAULT_OUTPUT_DIR

DESCRIPTION = (
    "Each cycle starts a session of a fake talking avatar under a fresh id. A v1 client "
    "that publishes nothing joins, receives the avatar's frames until 60 come back, and "
    "once a second pushes a short reply as a stream to agent_audio; every third is longer "
    "and is cut with clear_buffer while its first frames play, leaving that stream open. "
    "The avatar's on_interrupt() flushes "
    "{flush}. The session is then stopped, and the runtime is read once it is ready "
    "again: the avatar must hold no reply, call or interrupted reply."
)

_FLUSHES = {
    "all": "the whole output, as the class's default does",
    "audio": "only the sound, so the frames already rendered play out silent",
    "none": "nothing, so the frames already rendered play out with their speech",
}


def _flushes_some_tracks() -> bool:
    """Whether this runtime's output.flush() can flush only some tracks."""
    from reactor_runtime.interface.internal.reactor_core import OutputStream

    return "tracks" in inspect.signature(OutputStream.flush).parameters


@pytest.fixture(params=list(_FLUSHES))
def flush(request: pytest.FixtureRequest) -> str:
    """What the avatar's on_interrupt() flushes in this run."""
    if request.param != "all" and not _flushes_some_tracks():
        pytest.skip("this runtime leaves the frames of an interrupt to no model")
    return request.param


@pytest.fixture
def runtime(
    request: pytest.FixtureRequest, flush: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[RuntimeProcess]:
    """A runtime serving the fake avatar, its log kept beside the reports."""
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ENDURANCE_AVATAR_FLUSH", flush)
    proc = RuntimeProcess(
        DEFAULT_OUTPUT_DIR / f"{request.node.name}-runtime.log",
        model_dir=SUITE_DIR / "model-avatar",
    )
    try:
        proc.wait_ready()
        yield proc
    finally:
        proc.stop()


async def test_avatar_session_churn(runtime: RuntimeProcess, flush: str) -> None:
    """Release every reply and call a session held once it has stopped, every time."""
    frame = gray_frame()

    async def cycle(n: int) -> CycleOutcome:
        session = runtime.request("POST", "/start_session", {"session_id": f"avatar-{n}"})[1]
        client = AvatarClient(runtime, session["session_id"])
        failures: list[str] = []
        try:
            received = await client.open(frame)
            status, _ = runtime.request("POST", "/stop_session", {})
            if status != 200:
                failures.append(f"the stop answered {status}")
            elif not await client.stream_until_dropped(frame, CLOSE_TIMEOUT_S):
                failures.append(
                    f"the connection was still open {CLOSE_TIMEOUT_S:g}s after the stop"
                )
        finally:
            client.close()
        try:
            runtime.wait_ready(timeout_s=CLOSE_TIMEOUT_S)
        except TimeoutError:
            failures.append(f"the session was not ready {CLOSE_TIMEOUT_S:g}s after the stop")
        return CycleOutcome(
            received=received, unanswered=client.collect_unanswered(), stop_failures=failures
        )

    await run_cycles(
        runtime,
        test_name="avatar-session-churn" if flush == "all" else f"avatar-session-churn-{flush}",
        description=DESCRIPTION.format(flush=_FLUSHES[flush]),
        cycle=cycle,
    )
