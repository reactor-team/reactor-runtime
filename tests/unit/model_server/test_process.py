"""The model server's process: check the deployment, load, serve, and run end to end."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

from reactor_runtime import log
from reactor_runtime.core import (
    SHM_PAGE_BYTES,
    HealthStatus,
    ModelServerConfig,
    RuntimeState,
    SharedMemoryConfig,
    shm_slot_bytes,
)
from reactor_runtime.model_server import (
    LinkConfig,
    ModelClient,
    ModelServer,
    PayloadTooLarge,
    ServerRequest,
)
from reactor_runtime.model_server.__main__ import main as model_server_main
from reactor_runtime.model_server.config import ServerProcessConfig, server_process_config
from reactor_runtime.model_server.process import ModelServerProcess


@dataclass(frozen=True)
class Tick:
    pixels: np.ndarray


@dataclass(frozen=True)
class Frame:
    pixels: np.ndarray


class Doubler(ModelServer[Tick, Frame]):
    def load(self, config_path: Path | None) -> None:
        self.loaded_from = config_path

    def step(self, requests: list[ServerRequest[Any]]) -> list[Any]:
        return [Frame(r.payload.pixels * 2) for r in requests]


class BrokenLoad(Doubler):
    def load(self, config_path: Path | None) -> None:
        raise RuntimeError("no weights")


class WarmUp(Doubler):
    warmed_at: ClassVar[list[int]] = []

    def load(self, config_path: Path | None) -> None:
        WarmUp.warmed_at.append(self.max_batch)


class ClassBatch(WarmUp):
    max_batch = 2


# Every block one page of the slot bound, so the volumes below are whole pages
# of it on any host.
_BLOCK = SHM_PAGE_BYTES
_SLOT = shm_slot_bytes(_BLOCK, _BLOCK)


def _process(
    root: Path,
    ref: str = f"{__name__}:Doubler",
    sessions: int = 1,
    max_batch: int | None = None,
) -> ModelServerProcess:
    for slot in range(sessions):
        (root / f"s{slot}").mkdir(exist_ok=True)
    config = ServerProcessConfig(
        socket=str(root / "sock"), max_sessions=sessions, slot_directory=str(root / "s{slot}")
    )
    model_server = ModelServerConfig(import_ref=ref, max_batch=max_batch)
    shared_memory = SharedMemoryConfig(input_bytes=_BLOCK, output_bytes=_BLOCK)
    return ModelServerProcess(model_server, shared_memory, root / "config.yml", config)


def test_it_loads_the_model_then_serves_sessions_over_shared_memory(tmp_path: Path) -> None:
    process = _process(tmp_path)
    (tmp_path / "s0" / "rrms_m0_left_0").write_bytes(b"x")  # a previous run's output block

    async def run() -> np.ndarray:
        assert process.state() is RuntimeState.LOADING
        await process.start()
        assert process.state() is RuntimeState.AVAILABLE
        assert (log.get_state(), log.get_runtime_state()) == (None, "available")
        assert not (tmp_path / "s0" / "rrms_m0_left_0").exists()
        config = LinkConfig(socket=str(tmp_path / "sock"), slot=0, shm_dir=tmp_path / "s0")
        client = await asyncio.to_thread(ModelClient.connect, config)
        await asyncio.to_thread(client.reset)
        frame = await asyncio.to_thread(client.step, Tick(np.arange(8, dtype=np.uint8)))
        client.close()
        await process.drain()
        await process.stop()
        return frame.pixels

    pixels = asyncio.run(run())

    np.testing.assert_array_equal(pixels, np.arange(8, dtype=np.uint8) * 2)
    assert process.state() is RuntimeState.TERMINATED
    assert log.get_runtime_state() == "terminated"
    assert process.health().status is HealthStatus.UNHEALTHY


@pytest.mark.parametrize(
    ("ref", "match"),
    [
        ("json:dumps", "does not name a ModelServer subclass"),
        (f"{__name__}:Missing", "does not name a ModelServer subclass"),
    ],
)
def test_a_manifest_that_names_no_model_server_stops_the_start(
    tmp_path: Path, ref: str, match: str
) -> None:
    with pytest.raises(SystemExit, match=match):
        asyncio.run(_process(tmp_path, ref).start())


def test_a_missing_slot_directory_stops_the_start_before_the_load(tmp_path: Path) -> None:
    process = _process(tmp_path, sessions=2)
    (tmp_path / "s1").rmdir()

    with pytest.raises(SystemExit, match="slot 1's shared-memory directory"):
        asyncio.run(process.start())


def test_a_slot_path_that_is_not_a_directory_stops_the_start(tmp_path: Path) -> None:
    process = _process(tmp_path, sessions=2)
    (tmp_path / "s1").rmdir()
    (tmp_path / "s1").write_bytes(b"")

    with pytest.raises(SystemExit, match=r"slot 1's shared-memory path .*s1 is not a directory"):
        asyncio.run(process.start())


class _Volume:
    """``os.statvfs`` for a volume of *total* bytes, its free space what its files leave."""

    def __init__(self, total: int) -> None:
        self.total = total

    def __call__(self, path: Path) -> Any:
        page = SHM_PAGE_BYTES
        used = sum(-(-f.stat().st_size // page) * page for f in Path(path).iterdir())
        return SimpleNamespace(
            f_frsize=page, f_blocks=self.total // page, f_bavail=(self.total - used) // page
        )


def test_a_full_slot_volume_starts_once_the_previous_runs_blocks_are_reclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = _process(tmp_path)
    monkeypatch.setattr("reactor_runtime.model_server.process.os.statvfs", _Volume(_SLOT))
    # A run killed while a session held a request block and its retired one:
    # the volume is full until the model server reclaims its output block.
    (tmp_path / "s0" / "rrms_m0_left").write_bytes(b"x" * _BLOCK)
    (tmp_path / "s0" / "rrms_s0_left").write_bytes(b"x" * _BLOCK)
    (tmp_path / "s0" / "rrms_s0_retired").write_bytes(b"x" * _BLOCK)

    async def run() -> RuntimeState:
        await process.start()
        try:
            return process.state()
        finally:
            await process.stop()

    assert asyncio.run(run()) is RuntimeState.AVAILABLE
    assert sorted(f.name for f in (tmp_path / "s0").iterdir()) == [
        "rrms_s0_left",
        "rrms_s0_retired",
    ]


def test_a_slot_volume_smaller_than_the_slot_bound_stops_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = _process(tmp_path)
    small = _SLOT - _BLOCK
    monkeypatch.setattr("reactor_runtime.model_server.process.os.statvfs", _Volume(small))

    with pytest.raises(
        SystemExit,
        match=(
            rf"holds {small} bytes and one session needs up to {_SLOT} "
            r"\(2 \* input \+ output of model\.resources\.sessions\.shared_memory,"
        ),
    ):
        asyncio.run(process.start())


def test_a_failed_load_terminates_and_asks_the_process_to_exit_cleanly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    process = _process(tmp_path, f"{__name__}:BrokenLoad")
    shutdowns: list[bool] = []
    process.request_shutdown = lambda *, failure=False: shutdowns.append(failure)

    with caplog.at_level(logging.ERROR, logger="reactor_runtime.model_server.process"):
        asyncio.run(process.start())

    assert process.state() is RuntimeState.TERMINATED
    assert process.health().status is HealthStatus.UNHEALTHY
    assert shutdowns == [False]
    [record] = [r for r in caplog.records if r.getMessage() == "the model failed to load"]
    assert record.exc_info is not None
    assert "no weights" in str(record.exc_info[1])
    assert not (tmp_path / "sock").exists()


def _start_and_stop(process: ModelServerProcess) -> None:
    async def run() -> None:
        await process.start()
        await process.drain()
        await process.stop()

    asyncio.run(run())


def _warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno == logging.WARNING]


@pytest.fixture(autouse=True)
def _fresh_warm_ups() -> None:
    WarmUp.warmed_at.clear()


@pytest.mark.parametrize(
    ("sessions", "max_batch"),
    [(2, 2), (3, 1), (1, 2)],
    ids=["as-many-sessions", "more-sessions-in-turn", "fewer-sessions"],
)
def test_the_model_loads_with_the_manifests_max_batch_whatever_the_session_count(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sessions: int, max_batch: int
) -> None:
    process = _process(tmp_path, f"{__name__}:WarmUp", sessions=sessions, max_batch=max_batch)

    with caplog.at_level(logging.INFO, logger="reactor_runtime.model_server.process"):
        _start_and_stop(process)

    assert WarmUp.warmed_at == [max_batch]
    assert _warnings(caplog) == []
    [loaded] = [r for r in caplog.records if r.getMessage() == "model loaded"]
    fields = getattr(loaded, "reactor_fields", {})
    assert (fields["max_batch"], fields["sessions"]) == (max_batch, sessions)


def test_without_a_manifest_or_class_value_the_model_loads_with_one(tmp_path: Path) -> None:
    _start_and_stop(_process(tmp_path, f"{__name__}:WarmUp"))

    assert WarmUp.warmed_at == [1]


class InheritsClassBatch(ClassBatch):
    pass


@pytest.mark.parametrize(
    ("model", "manifest", "served"),
    [
        ("ClassBatch", None, 2),
        ("InheritsClassBatch", None, 2),
        ("ClassBatch", 2, 2),
        ("ClassBatch", 1, 1),
    ],
    ids=["class-only", "inherited", "manifest-equal", "manifest-lower"],
)
def test_a_class_max_batch_serves_beside_the_manifest_and_warns(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    model: str,
    manifest: int | None,
    served: int,
) -> None:
    ref = f"{__name__}:{model}"
    process = _process(tmp_path, ref, sessions=2, max_batch=manifest)

    with caplog.at_level(logging.WARNING, logger="reactor_runtime.model_server.process"):
        _start_and_stop(process)

    assert WarmUp.warmed_at == [served]
    [warning] = _warnings(caplog)
    if manifest is None:
        assert "reactor-runtime 3.13.0 refuses it" in warning.getMessage()
        assert "move the class's value to runtime.model_server.max_batch in reactor.yaml" in (
            warning.getMessage()
        )
    else:
        assert "remove max_batch from the class; reactor.yaml already sets it" in (
            warning.getMessage()
        )
    assert getattr(warning, "reactor_fields", {}) == {
        "model": ref,
        "class_max_batch": 2,
        "max_batch": served,
    }


def test_a_manifest_max_batch_above_the_class_stops_the_start(tmp_path: Path) -> None:
    process = _process(tmp_path, f"{__name__}:ClassBatch", sessions=3, max_batch=3)
    with pytest.raises(
        SystemExit, match=r"max_batch is 3, above ClassBatch\.max_batch = 2: remove max_batch"
    ):
        asyncio.run(process.start())


def test_a_misspelled_module_stops_the_start_naming_it(tmp_path: Path) -> None:
    with pytest.raises(
        SystemExit,
        match=r"runtime\.model_server\.import 'doubleer:Doubler' names module 'doubleer', which",
    ):
        asyncio.run(_process(tmp_path, "doubleer:Doubler").start())


def test_a_module_the_model_imports_and_lacks_is_the_models_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "needs_more.py").write_text("import not_installed_package\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    try:
        with pytest.raises(ModuleNotFoundError, match="not_installed_package"):
            asyncio.run(_process(tmp_path, "needs_more:Model").start())
    finally:
        sys.modules.pop("needs_more", None)


# -- the configuration ----------------------------------------------------------------------


def test_the_process_configuration_needs_the_session_count_and_the_slot_directories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("REACTOR_MAX_SESSIONS", raising=False)
    monkeypatch.setenv("REACTOR_SHM_SLOT_DIR", "/run/reactor-shm/s{slot}")
    with pytest.raises(SystemExit, match="REACTOR_MAX_SESSIONS"):
        server_process_config()
    monkeypatch.setenv("REACTOR_MAX_SESSIONS", "3")
    monkeypatch.setenv("REACTOR_SHM_SLOT_DIR", "/dev/shm")
    with pytest.raises(SystemExit, match="REACTOR_SHM_SLOT_DIR"):
        server_process_config()
    monkeypatch.setenv("REACTOR_SHM_SLOT_DIR", "/run/reactor-shm/s{slot}")
    monkeypatch.delenv("REACTOR_MODEL_SERVER_SOCKET", raising=False)
    monkeypatch.setenv("REACTOR_MODEL_SERVER_HEALTH_PORT", "9100")
    monkeypatch.setenv("REACTOR_MODEL_SERVER_STUCK_SECONDS", "45")

    config = server_process_config()

    assert (
        config.max_sessions,
        config.slot_directory,
        config.socket,
        config.health_port,
        config.stuck_after,
    ) == (3, "/run/reactor-shm/s{slot}", "/run/reactor-model-server/sock", 9100, 45.0)

    monkeypatch.setenv("REACTOR_MODEL_SERVER_SOCKET", "/run/elsewhere/sock")
    assert server_process_config().socket == "/run/elsewhere/sock"


def test_the_process_configuration_reads_the_link_codec(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REACTOR_MAX_SESSIONS", "1")
    monkeypatch.setenv("REACTOR_SHM_SLOT_DIR", "/run/reactor-shm/s{slot}")
    monkeypatch.delenv("REACTOR_MODEL_SERVER_CODEC", raising=False)
    assert server_process_config().codec == "pickle"
    monkeypatch.setenv("REACTOR_MODEL_SERVER_CODEC", "typed")
    assert server_process_config().codec == "typed"
    monkeypatch.setenv("REACTOR_MODEL_SERVER_CODEC", "json")
    with pytest.raises(
        SystemExit, match="REACTOR_MODEL_SERVER_CODEC 'json' must be one of pickle, typed"
    ):
        server_process_config()


# -- end to end -----------------------------------------------------------------------------


_MODEL = """
from dataclasses import dataclass
import numpy as np
from reactor_runtime.model_server import ModelServer

@dataclass(frozen=True)
class Tick:
    pixels: np.ndarray

@dataclass(frozen=True)
class Frame:
    pixels: np.ndarray

class Doubler(ModelServer):
    def step(self, requests):
        return [Frame(r.payload.pixels * 2) for r in requests]
"""


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _health(port: int) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as response:
            return json.loads(response.read())
    except (urllib.error.URLError, ConnectionError):
        return None


def _spawn(
    root: Path,
    model: str,
    ref: str = "doubler:Doubler",
    max_batch: int | None = None,
    output: str = "64Ki",
) -> tuple[subprocess.Popen[bytes], int]:
    """Start ``python -m reactor_runtime.model_server`` on a workspace holding *model*."""
    (root / f"{ref.partition(':')[0]}.py").write_text(model)
    manifest = textwrap.dedent(
        f"""\
        model:
          resources:
            sessions:
              shared_memory:
                input: 64Ki
                output: {output}
        runtime:
          import: app:App
          model_server:
            import: {ref}
        """
    )
    if max_batch is not None:
        manifest += f"    max_batch: {max_batch}\n"
    (root / "reactor.yaml").write_text(manifest)
    (root / "s0").mkdir()
    port = _free_port()
    env = {
        **os.environ,
        "REACTOR_MODEL_SERVER_SOCKET": str(root / "sock"),
        "REACTOR_MAX_SESSIONS": "1",
        "REACTOR_SHM_SLOT_DIR": str(root / "s{slot}"),
        "REACTOR_MODEL_SERVER_HEALTH_PORT": str(port),
        "HOST": "127.0.0.1",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "reactor_runtime.model_server"],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return process, port


def test_python_m_model_server_serves_a_workspace_and_stops_on_sigterm(tmp_path: Path) -> None:
    server, port = _spawn(tmp_path, _MODEL)
    try:
        deadline = time.monotonic() + 60
        while (_health(port) or {}).get("state") != "available":
            assert server.poll() is None, server.stdout.read().decode() if server.stdout else ""
            assert time.monotonic() < deadline, "the model server did not become available"
            time.sleep(0.1)

        sys.path.insert(0, str(tmp_path))
        try:
            import doubler  # type: ignore[import-not-found]  # ty: ignore[unresolved-import]  # the workspace's own module
        finally:
            sys.path.remove(str(tmp_path))
        config = LinkConfig(socket=str(tmp_path / "sock"), slot=0, shm_dir=tmp_path / "s0")
        client = ModelClient.connect(config)
        client.reset()
        frame = client.step(doubler.Tick(np.full(4, 3, dtype=np.uint8)))
        client.close()
        np.testing.assert_array_equal(frame.pixels, np.full(4, 6, dtype=np.uint8))

        server.send_signal(signal.SIGTERM)
        assert server.wait(timeout=60) == 0
        assert not (tmp_path / "sock").exists()
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()
        sys.modules.pop("doubler", None)


_SIZED = _MODEL + textwrap.dedent(
    """
    class Sized(ModelServer):
        def step(self, requests):
            return [Frame(np.ones(int(r.payload.pixels[0]), dtype=np.uint8)) for r in requests]
    """
)


def _wait_available(server: subprocess.Popen[bytes], port: int) -> None:
    deadline = time.monotonic() + 60
    while (_health(port) or {}).get("state") != "available":
        assert server.poll() is None, server.stdout.read().decode() if server.stdout else ""
        assert time.monotonic() < deadline, "the model server did not become available"
        time.sleep(0.1)


def _stop(server: subprocess.Popen[bytes]) -> None:
    if server.poll() is None:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


def test_a_result_past_its_block_names_a_size_that_serves_it(tmp_path: Path) -> None:
    # Across real processes and real shared memory: the result is refused with
    # a size to set, the session goes on, and a model server given that size
    # returns the same result.
    sys.modules.pop("doubler", None)
    first = tmp_path / "first"
    first.mkdir()
    server, port = _spawn(first, _SIZED, "doubler:Sized")
    try:
        _wait_available(server, port)
        sys.path.insert(0, str(first))
        try:
            import doubler  # type: ignore[import-not-found]  # ty: ignore[unresolved-import]  # the workspace's own module
        finally:
            sys.path.remove(str(first))
        client = ModelClient.connect(
            LinkConfig(socket=str(first / "sock"), slot=0, shm_dir=first / "s0")
        )
        client.reset()
        with pytest.raises(PayloadTooLarge) as refused:
            client.step(doubler.Tick(np.array([100_000], dtype=np.int64)))
        assert str(refused.value) == (
            "a result's arrays hold 100000 bytes (97.7 KiB), above the 65536 bytes (64.0 KiB) "
            "of its shared-memory block: set model.resources.sessions.shared_memory.output to "
            "128Ki or more in reactor.yaml"
        )
        assert client.step(doubler.Tick(np.array([16], dtype=np.int64))).pixels.nbytes == 16
        client.close()
    finally:
        _stop(server)

    second = tmp_path / "second"
    second.mkdir()
    server, port = _spawn(second, _SIZED, "doubler:Sized", output="128Ki")
    try:
        _wait_available(server, port)
        client = ModelClient.connect(
            LinkConfig(socket=str(second / "sock"), slot=0, shm_dir=second / "s0")
        )
        client.reset()
        frame = client.step(doubler.Tick(np.array([100_000], dtype=np.int64)))
        client.close()
        np.testing.assert_array_equal(frame.pixels, np.ones(100_000, dtype=np.uint8))
    finally:
        _stop(server)
        sys.modules.pop("doubler", None)


def test_the_model_server_logs_a_sessions_shared_memory_use_when_it_ends(tmp_path: Path) -> None:
    sys.modules.pop("doubler", None)
    server, port = _spawn(tmp_path, _SIZED, "doubler:Sized")
    try:
        _wait_available(server, port)
        sys.path.insert(0, str(tmp_path))
        try:
            import doubler  # type: ignore[import-not-found]  # ty: ignore[unresolved-import]  # the workspace's own module
        finally:
            sys.path.remove(str(tmp_path))
        client = ModelClient.connect(
            LinkConfig(socket=str(tmp_path / "sock"), slot=0, shm_dir=tmp_path / "s0")
        )
        client.reset()
        for size in (100, 5000, 300):
            assert client.step(doubler.Tick(np.array([size], dtype=np.int64))).pixels.nbytes == size
        client.close()
        deadline = time.monotonic() + 30
        while (tmp_path / "s0").exists() and any((tmp_path / "s0").iterdir()):
            assert time.monotonic() < deadline, "the model server kept the session's blocks"
            time.sleep(0.05)
    finally:
        _stop(server)
        sys.modules.pop("doubler", None)
    output = server.stdout.read().decode() if server.stdout else ""
    [line] = [line for line in output.splitlines() if "shared memory use" in line]
    for field in (
        "model.resources.sessions.shared_memory.output",
        "largest_bytes=5000",
        "block_bytes=65536",
        "messages=3",
        "slot=0",
    ):
        assert field in line, line


def test_python_m_model_server_loads_with_max_batch_from_reactor_yaml(tmp_path: Path) -> None:
    model = _MODEL + textwrap.dedent(
        """
        from pathlib import Path

        class Recorded(Doubler):
            def load(self, config_path):
                Path("loaded_max_batch").write_text(str(self.max_batch))
        """
    )
    server, port = _spawn(tmp_path, model, "doubler:Recorded", max_batch=3)
    try:
        deadline = time.monotonic() + 60
        while (_health(port) or {}).get("state") != "available":
            assert server.poll() is None, server.stdout.read().decode() if server.stdout else ""
            assert time.monotonic() < deadline, "the model server did not become available"
            time.sleep(0.1)
        assert (tmp_path / "loaded_max_batch").read_text() == "3"
        server.send_signal(signal.SIGTERM)
        assert server.wait(timeout=60) == 0
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()


def test_python_m_model_server_exits_cleanly_when_the_model_fails_to_load(tmp_path: Path) -> None:
    model = _MODEL + textwrap.dedent(
        """
        class Broken(Doubler):
            def load(self, config_path):
                raise RuntimeError("no weights")
        """
    )
    server, _ = _spawn(tmp_path, model, "doubler:Broken")
    try:
        assert server.wait(timeout=60) == 0
        output = server.stdout.read().decode() if server.stdout else ""
        assert "the model failed to load" in output
        assert "no weights" in output
        assert not (tmp_path / "sock").exists()
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()


def test_python_m_model_server_finishes_the_load_then_exits_on_a_sigterm_during_it(
    tmp_path: Path,
) -> None:
    model = _MODEL + textwrap.dedent(
        """
        import pathlib, time

        class Slow(Doubler):
            def load(self, config_path):
                pathlib.Path("loading").touch()
                while not pathlib.Path("release").exists():
                    time.sleep(0.05)
                pathlib.Path("loaded").touch()
        """
    )
    server, _ = _spawn(tmp_path, model, "doubler:Slow")
    try:
        deadline = time.monotonic() + 60
        while not (tmp_path / "loading").exists():
            assert server.poll() is None, server.stdout.read().decode() if server.stdout else ""
            assert time.monotonic() < deadline, "the model never started loading"
            time.sleep(0.05)
        server.send_signal(signal.SIGTERM)
        time.sleep(0.5)
        assert server.poll() is None, "the SIGTERM cut the load short"
        (tmp_path / "release").touch()

        assert server.wait(timeout=60) == 0
        output = server.stdout.read().decode() if server.stdout else ""
        assert (tmp_path / "loaded").exists()
        assert "shutdown requested" in output
        assert not (tmp_path / "sock").exists()
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()


def test_model_server_main_refuses_bad_secrets_before_the_manifest_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REACTOR_SECRETS_EXPECTED_KEYS", "not json")

    with pytest.raises(SystemExit, match="JSON array"):
        model_server_main()
