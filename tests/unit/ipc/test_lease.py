"""Leased spans: a held range is never reused; a span is released when its array is gone."""

from __future__ import annotations

import gc
import random
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from reactor_runtime.ipc import SharedSlot
from reactor_runtime.ipc.lease import (
    ALIGN,
    LeaseReader,
    Spans,
    SpansClosed,
    SpansFull,
    aligned,
    leased_array,
)


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[0] + b[1] and b[0] < a[0] + a[1]


@pytest.mark.parametrize("seed", range(20))
def test_reserved_spans_never_overlap_a_held_span_and_all_come_back(seed: int) -> None:
    # The oracle is the set of byte ranges the test itself holds; it does not
    # read the allocator's free list.
    rng = random.Random(seed)
    size = ALIGN * rng.randint(8, 64)
    spans = Spans(size)
    held: dict[int, tuple[int, int]] = {}
    last_hold = 0
    for _ in range(400):
        if held and rng.random() < 0.45:
            hold = rng.choice(list(held))
            assert spans.release(hold)
            del held[hold]
            assert not spans.release(hold)
            continue
        lengths = [rng.randint(0, size // 3) for _ in range(rng.randint(1, 4))]
        if not spans.fits(lengths):
            with pytest.raises(ValueError, match="do not fit"):
                spans.reserve(lengths, time.monotonic())
            continue
        before = (spans.held, spans.held_bytes)
        try:
            got = spans.reserve(lengths, time.monotonic())
        except SpansFull:
            assert (spans.held, spans.held_bytes) == before
            continue
        assert len(got) == len(lengths)
        for (hold, offset), nbytes in zip(got, lengths, strict=True):
            assert hold > last_hold
            last_hold = hold
            new = (offset, aligned(nbytes))
            assert offset % ALIGN == 0
            assert offset >= 0
            assert offset + new[1] <= size
            assert not any(_overlap(new, other) for other in held.values())
            held[hold] = new
        assert spans.held == len(held)
        assert spans.held_bytes == sum(length for _, length in held.values())
    for hold in list(held):
        assert spans.release(hold)
    assert spans.reserve([size], time.monotonic()) == [(last_hold + 1, 0)]


def test_a_reservation_that_does_not_fit_the_whole_block_is_refused_at_once() -> None:
    spans = Spans(4 * ALIGN)
    with pytest.raises(ValueError, match="do not fit"):
        spans.reserve([2 * ALIGN, 2 * ALIGN + 1], time.monotonic() + 10)
    assert spans.held == 0


def test_a_release_on_another_thread_wakes_a_waiting_reservation() -> None:
    spans = Spans(2 * ALIGN)
    [(first, _)] = spans.reserve([2 * ALIGN], time.monotonic())
    threading.Timer(0.1, spans.release, (first,)).start()
    started = time.monotonic()
    [(second, offset)] = spans.reserve([ALIGN], started + 5)
    assert (second, offset) == (first + 1, 0)
    assert time.monotonic() - started < 2


def test_close_wakes_a_waiting_reservation_and_a_later_release_is_ignored() -> None:
    spans = Spans(ALIGN)
    [(hold, _)] = spans.reserve([ALIGN], time.monotonic())
    threading.Timer(0.1, spans.close).start()
    started = time.monotonic()
    with pytest.raises(SpansClosed):
        spans.reserve([ALIGN], started + 5)
    assert time.monotonic() - started < 2
    assert not spans.release(hold)
    with pytest.raises(SpansClosed):
        spans.reserve([ALIGN], time.monotonic() + 5)


def _view(data: bytes) -> memoryview:
    return memoryview(data)


def test_a_leased_array_and_every_view_of_it_are_read_only() -> None:
    array = leased_array(_view(bytes(range(16))), np.dtype(np.uint8), (4, 4), lambda: None)
    for view in (array, array[1:], array.T, array.reshape(-1), np.asarray(array), array.view()):
        assert not view.flags.writeable
        with pytest.raises(ValueError, match="WRITEABLE"):
            view.flags.writeable = True
        with pytest.raises(ValueError, match="read-only"):
            view[...] = 0


def test_the_release_runs_only_after_the_array_and_every_view_of_it_are_gone() -> None:
    released: list[int] = []
    array = leased_array(_view(bytes(32)), np.dtype(np.float32), (2, 4), lambda: released.append(1))
    row = array[1]
    asarray = np.asarray(array)
    del array
    gc.collect()
    assert released == []
    del row
    gc.collect()
    assert released == []
    del asarray
    gc.collect()
    assert released == [1]


@pytest.mark.parametrize(
    ("view", "shape"),
    [
        pytest.param(memoryview(bytearray(16)), (16,), id="writable view"),
        pytest.param(memoryview(b""), (0,), id="empty view"),
        pytest.param(memoryview(bytes(16)), (3, 5), id="shape short of the view"),
    ],
)
def test_a_leased_array_needs_a_read_only_view_its_shape_fills(
    view: memoryview, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="leased array"):
        leased_array(view, np.dtype(np.uint8), shape, lambda: None)


@pytest.fixture
def block(tmp_path: Path) -> Iterator[SharedSlot]:
    slot = SharedSlot(initial_bytes=4 * ALIGN, directory=tmp_path)
    slot.buffer[: 4 * ALIGN] = bytes(range(256))
    yield slot
    slot.close()


def test_a_reader_leases_the_writers_bytes_and_counts_live_arrays(
    tmp_path: Path, block: SharedSlot
) -> None:
    released: list[int] = []
    reader = LeaseReader(tmp_path, released.append)
    reader.attach(block.name)
    array = reader.lease(ALIGN, 2 * ALIGN, np.dtype(np.uint8), (2, ALIGN), hold=7)
    np.testing.assert_array_equal(array.reshape(-1), np.arange(ALIGN, 3 * ALIGN, dtype=np.uint8))
    assert reader.live == (1, 2 * ALIGN)
    del array
    gc.collect()
    assert released == [7]
    assert reader.live == (0, 0)
    reader.close()


@pytest.mark.parametrize(
    ("offset", "nbytes", "hold"),
    [
        pytest.param(ALIGN + 1, ALIGN - 1, 2, id="unaligned"),
        pytest.param(3 * ALIGN, 2 * ALIGN, 2, id="past the block"),
        pytest.param(0, ALIGN, 1, id="a hold id that does not rise"),
    ],
)
def test_a_reader_refuses_a_lease_it_cannot_trust(
    tmp_path: Path, block: SharedSlot, offset: int, nbytes: int, hold: int
) -> None:
    reader = LeaseReader(tmp_path, lambda _: None)
    reader.attach(block.name)
    kept = reader.lease(0, ALIGN, np.dtype(np.uint8), (ALIGN,), hold=1)
    with pytest.raises(ValueError, match=r"leased span|hold id"):
        reader.lease(offset, nbytes, np.dtype(np.uint8), (nbytes,), hold=hold)
    assert reader.live == (1, ALIGN)
    del kept
    reader.close()


def test_an_array_kept_past_the_readers_close_stays_readable(
    tmp_path: Path, block: SharedSlot
) -> None:
    reader = LeaseReader(tmp_path, lambda _: None)
    reader.attach(block.name)
    array = reader.lease(0, ALIGN, np.dtype(np.uint8), (ALIGN,), hold=1)
    reader.close()
    block.close()
    np.testing.assert_array_equal(array, np.arange(ALIGN, dtype=np.uint8))


def test_a_batch_release_frees_every_span_or_none() -> None:
    spans = Spans(4 * ALIGN)
    [(first, _), (second, _)] = spans.reserve([ALIGN, ALIGN], time.monotonic())
    assert not spans.release_all([first, first + 99])
    assert not spans.release_all([first, first])
    assert spans.held == 2
    assert spans.release_all([first, second])
    assert spans.held == 0


def test_an_array_alive_at_interpreter_exit_is_not_released() -> None:
    script = (
        "import numpy as np\n"
        "from reactor_runtime.ipc.lease import leased_array\n"
        "kept = leased_array(memoryview(bytes(8)), np.dtype(np.uint8), (8,),"
        " lambda: print('released', flush=True))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert "released" not in done.stdout


def test_a_release_that_runs_while_the_reader_holds_its_lock_does_not_deadlock(
    tmp_path: Path, block: SharedSlot
) -> None:
    # A collection can run inside the reader's own locked section, on the
    # same thread, and run a leased array's release there.
    released: list[int] = []
    reader = LeaseReader(tmp_path, released.append)
    reader.attach(block.name)

    def collect_under_lock() -> None:
        with reader._lock:
            gc.collect()

    worker = threading.Thread(target=collect_under_lock, daemon=True)
    gc.disable()
    try:
        cycle: list[object] = [reader.lease(0, ALIGN, np.dtype(np.uint8), (ALIGN,), hold=1)]
        cycle.append(cycle)
        del cycle
        worker.start()
        worker.join(timeout=5)
    finally:
        gc.enable()
    assert not worker.is_alive()
    assert released == [1]
    assert reader.live == (0, 0)
    reader.close()


def test_a_lease_the_reader_refuses_leaves_no_live_array(tmp_path: Path, block: SharedSlot) -> None:
    reader = LeaseReader(tmp_path, lambda _: None)
    reader.attach(block.name)
    with pytest.raises(ValueError, match="leased array"):
        reader.lease(0, ALIGN, np.dtype(np.uint8), (ALIGN + 1,), hold=1)
    assert reader.live == (0, 0)
    reader.close()
