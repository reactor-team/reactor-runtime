"""Leased spans: a writer's block split into ranges that a reader holds until it releases them.

:class:`Spans` is the writer's side: a first-fit allocator over one block. A
message reserves one span per array, all or none, under one deadline; each
span gets a hold id, and the writer never reserves a range that a hold still
covers. A span is free again when its hold is released: by the reader, or by
the writer when the message is not sent.

:func:`leased_array` is the reader's side: a read-only array over a span.
Every view of it keeps its first array alive, so the release callback runs only
after the array and every view of it are gone.
"""

from __future__ import annotations

import functools
import itertools
import threading
import time
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from reactor_runtime.ipc.slot import SlotReader

ALIGN = 64
"""Every span starts on, and is a whole number of, this many bytes."""


class SpansFull(Exception):  # noqa: N818 (named for the state a caller catches)
    """The spans a message needs did not come free before its deadline."""


class SpansClosed(Exception):  # noqa: N818 (named for the state a caller catches)
    """The block's spans are closed: its link is gone."""


def aligned(nbytes: int) -> int:
    """The bytes a span of *nbytes* takes in its block: at least :data:`ALIGN`, a multiple of it."""
    return max(ALIGN, -(-nbytes // ALIGN) * ALIGN)


class Spans:
    """The spans of one writer block, each held from its reservation until its release.

    Thread-safe: a writer reserves while a reader thread applies releases.

    Args:
        size: The block's size in bytes.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self._free: list[tuple[int, int]] = [(0, size)]
        self._held: dict[int, tuple[int, int]] = {}
        self._ids = itertools.count(1)
        self._cond = threading.Condition()
        self._closed = False

    def fits(self, lengths: Sequence[int]) -> bool:
        """Whether spans of *lengths* fit the whole block when nothing is held."""
        return sum(aligned(n) for n in lengths) <= self.size

    def reserve(self, lengths: Sequence[int], deadline: float) -> list[tuple[int, int]]:
        """Reserve one span per entry of *lengths*, all or none; return ``(hold id, offset)`` each.

        Waits until *deadline* (:func:`time.monotonic`) for releases. Hold ids
        rise across calls and are never reused.

        Raises:
            ValueError: The spans do not fit the whole block (:meth:`fits`).
            SpansFull: They did not come free before *deadline*.
            SpansClosed: :meth:`close` ran, before or during the wait.
        """
        if not self.fits(lengths):
            raise ValueError(f"spans of {sum(lengths)} bytes do not fit a {self.size}-byte block")
        with self._cond:
            while True:
                if self._closed:
                    raise SpansClosed("the link is closed")
                placed = self._place([aligned(n) for n in lengths])
                if placed is not None:
                    holds = []
                    for offset, length in placed:
                        hold = next(self._ids)
                        self._held[hold] = (offset, length)
                        holds.append((hold, offset))
                    return holds
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SpansFull(
                        f"{sum(lengths)} bytes in {len(lengths)} spans did not come free in time: "
                        f"{len(self._held)} spans of {self.held_bytes} bytes are held"
                    )
                self._cond.wait(remaining)

    def release(self, hold: int) -> bool:
        """Free the span of *hold*; return ``False`` for an id that is not held."""
        return self.release_all((hold,))

    def release_all(self, holds: Sequence[int]) -> bool:
        """Free the spans of *holds*, all or none; return ``False`` if one is not held or repeats.

        A reservation that waits sees either every span free or none of them.
        """
        with self._cond:
            if len(set(holds)) != len(holds) or not all(h in self._held for h in holds):
                return False
            for hold in holds:
                self._free.append(self._held.pop(hold))
            self._merge()
            self._cond.notify_all()
            return True

    def close(self) -> None:
        """Free every span and wake every waiter with :class:`SpansClosed`. Idempotent."""
        with self._cond:
            self._closed = True
            self._held.clear()
            self._free = [(0, self.size)]
            self._cond.notify_all()

    @property
    def held(self) -> int:
        """How many spans are held."""
        with self._cond:
            return len(self._held)

    @property
    def held_bytes(self) -> int:
        """How many bytes the held spans take."""
        with self._cond:
            return sum(length for _, length in self._held.values())

    def _place(self, lengths: list[int]) -> list[tuple[int, int]] | None:
        """First fit for every length, in order, or ``None``; changes nothing when it fails."""
        free = list(self._free)
        placed = []
        for length in lengths:
            for index, (offset, room) in enumerate(free):
                if room >= length:
                    placed.append((offset, length))
                    if room == length:
                        free.pop(index)
                    else:
                        free[index] = (offset + length, room - length)
                    break
            else:
                return None
        self._free = free
        return placed

    def _merge(self) -> None:
        self._free.sort()
        merged: list[tuple[int, int]] = []
        for offset, length in self._free:
            if merged and merged[-1][0] + merged[-1][1] == offset:
                merged[-1] = (merged[-1][0], merged[-1][1] + length)
            else:
                merged.append((offset, length))
        self._free = merged


def leased_array(
    view: memoryview, dtype: np.dtype, shape: tuple[int, ...], on_release: Callable[[], None]
) -> np.ndarray:
    """Return a read-only array over *view* that calls *on_release* once it and its views are gone.

    *view* must be read-only. The array is built over it, so numpy refuses to
    make it or any view of it writable. Every view keeps the first array
    alive, and *on_release* runs when that one dies: on whichever thread drops
    the last reference, or in the garbage collector. It must not block, and
    must hold no reference to the array. It does not run at interpreter exit
    for an array that is still alive: an exit handler can still read it.

    Raises:
        ValueError: *view* is writable or empty, or *shape* and *dtype* do not
            hold exactly ``len(view)`` bytes.
    """
    if not view.readonly:
        raise ValueError("a leased array needs a read-only view")
    if not len(view) or int(np.prod(shape)) * dtype.itemsize != len(view):
        raise ValueError("a leased array's shape does not match its span")
    root = np.frombuffer(view, dtype=dtype)
    weakref.finalize(root, on_release).atexit = False
    return root.reshape(shape)


class LeaseReader(SlotReader):
    """A slot reader that also builds leased arrays over the attached block.

    Args:
        directory: Where the writer's blocks live.
        on_release: Called with a hold id when the last view of its array is
            gone. The same rules as for :func:`leased_array`'s callback hold.
    """

    def __init__(self, directory: Path | None, on_release: Callable[[int], None]) -> None:
        super().__init__(directory)
        self._on_release = on_release
        self._last_hold = 0
        self._live: dict[int, int] = {}
        # Reentrant: a collection that runs while this thread holds the lock can
        # run a leased array's release on this thread.
        self._lock = threading.RLock()

    def lease(
        self, offset: int, nbytes: int, dtype: np.dtype, shape: tuple[int, ...], hold: int
    ) -> np.ndarray:
        """Return the read-only array that hold *hold* names, over the attached block.

        Raises:
            RuntimeError: :meth:`attach` has not run.
            ValueError: The span is not aligned to :data:`ALIGN`, ends past
                the block, or *hold* does not rise above every earlier hold id.
        """
        if self._block is None:
            raise RuntimeError("attach() has not run")
        if offset % ALIGN or offset + nbytes > self._block.size:
            raise ValueError(
                f"leased span ({offset}, {nbytes}) is unaligned or ends past the block's "
                f"{self._block.size} bytes"
            )
        with self._lock:
            if hold <= self._last_hold:
                raise ValueError(f"hold id {hold} does not rise above {self._last_hold}")
            self._last_hold = hold
        view = self._block.buf[offset : offset + nbytes]
        array = leased_array(view, dtype, shape, functools.partial(self._released, hold))
        with self._lock:
            self._live[hold] = nbytes
        return array

    @property
    def live(self) -> tuple[int, int]:
        """How many leased arrays are alive, and how many bytes they view."""
        with self._lock:
            return len(self._live), sum(self._live.values())

    def _released(self, hold: int) -> None:
        with self._lock:
            self._live.pop(hold, None)
        self._on_release(hold)
