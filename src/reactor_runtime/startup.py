"""Time the phases of bringing a model up.

The runtime times the phases it runs itself: ``import`` (importing the model
class and reading its contract) and ``load`` (constructing the model and
running its ``load``). A model splits its own ``load`` further with
:func:`load_phase`::

    from reactor_runtime import load_phase


    class MyModel(ReactorApp):
        def load(self, config_path=None):
            with load_phase("weights"):
                self.net = read_weights()
            with load_phase("compile"):
                self.net = compile_and_warm_up(self.net)

The phases travel on the ``initialization_success`` transition of the
``/events`` stream, under ``detail.startup``, so whoever watches a process
start can say where its cold start went.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import Any

MAX_PHASES = 64
"""How many phases one startup records. Later ones run untimed."""

MAX_PHASE_NAME_LENGTH = 64
"""The longest phase name kept, in characters. A longer one is cut."""


class StartupTimeline:
    """The phases of one startup, in the order they began.

    Phases can nest, and can run on any thread that holds the context the
    timeline was entered in, so every access takes a lock.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Start the timeline now, by *clock*, which reads in seconds."""
        self._clock = clock
        self._lock = threading.Lock()
        self._started = clock()
        self._phases: list[dict[str, Any]] = []

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time the block as the phase *name*, inside the phase that is open.

        While the block runs, :func:`load_phase` records on this timeline. A
        phase that raises is recorded up to the error, which propagates.
        """
        name = name[:MAX_PHASE_NAME_LENGTH]
        opened = _open_phase.get()
        parent = opened[1] if opened is not None and opened[0] is self else ""
        began = self._clock()
        entry: dict[str, Any] = {
            "name": name,
            "start_ms": (began - self._started) * 1000.0,
            "part_of": parent,
        }
        with self._lock:
            if len(self._phases) < MAX_PHASES:
                self._phases.append(entry)
        token = _open_phase.set((self, name))
        try:
            yield
        finally:
            _open_phase.reset(token)
            with self._lock:
                entry["duration_ms"] = (self._clock() - began) * 1000.0

    def detail(self) -> dict[str, Any]:
        """Return the startup so far, ready for a transition's detail.

        Returns:
            ``total_ms``, the time since the timeline started, and ``phases``,
            the finished ones: each has its ``name``, ``start_ms`` (from the
            start of the timeline), ``duration_ms``, and ``part_of``, the
            phase whose time includes it, empty for one that stands alone.
        """
        with self._lock:
            return {
                "total_ms": (self._clock() - self._started) * 1000.0,
                "phases": [dict(p) for p in self._phases if "duration_ms" in p],
            }


_open_phase: ContextVar[tuple[StartupTimeline, str] | None] = ContextVar(
    "reactor_runtime_open_phase", default=None
)


@contextlib.contextmanager
def load_phase(name: str) -> Iterator[None]:
    """Time a part of the model's ``load``, such as reading weights or compiling.

    Use it as a context manager inside ``load``, or in anything ``load``
    calls. Phases nest. The block always runs: outside a load, or on a thread
    or in a process that ``load`` started itself, it runs untimed, so code
    that uses it also works in a script or a test. A startup keeps its first
    64 phases, and a name is cut at 64 characters.

    Work on a GPU can still be running when the call that queued it returns.
    Synchronize the device before the block ends when its time should count.

    Args:
        name: What the block does, in a word or two, e.g. ``"weights"``. Keep
            it the same from one start to the next, so starts can be compared.
    """
    opened = _open_phase.get()
    if opened is None:
        yield
        return
    with opened[0].phase(name):
        yield
