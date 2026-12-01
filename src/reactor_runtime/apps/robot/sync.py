"""Join camera frames and robot state of one capture by their capture stamp.

A robot stamps every frame and its state with one ``capture_time_us`` per
capture, and they reach the runtime separately: each camera on its own track,
the state on the data channel. The :class:`InputSynchronizer` holds the newest
of each in a ring per track and hands out a complete set, one item per track::

    sync = InputSynchronizer(
        tracks=("scene", "wrist"), data_tracks=("state",), tolerance_us=5_000
    )
    sync.push("scene", 1_000, scene_frame)
    sync.push("wrist", 3_000, wrist_frame)
    sync.push("state", 1_000, {"joints": [0.1, 0.2]})
    inputs = sync.take()  # InputSet(capture_time_us=1000, ..., skew_us={"wrist": 2000, ...})

A set is complete when every track holds an item whose stamp is within
``tolerance_us`` of the stamp of an item on the reference track. With the
default tolerance of zero, the stamps must be equal.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

SYNC_BUFFER_SIZE = 8
"""How many items each track keeps by default: a quarter of a second at 30 Hz."""


@dataclass(frozen=True)
class InputSet:
    """The items of one capture, one per track, each stamped within the tolerance.

    Attributes:
        capture_time_us: The stamp of the reference track's item, in
            microseconds on the robot's clock.
        frames: The item of each camera track, keyed by track name. Read-only.
        data: The item of each data track, keyed by track name. Read-only;
            empty when the synchronizer has no data tracks.
        skew_us: For every track, camera and data alike, the stamp of its item
            minus ``capture_time_us``, in microseconds: zero for the reference
            track and for an item stamped exactly with it. Read-only; empty
            when the set was built without it.
    """

    capture_time_us: int
    frames: Mapping[str, Any]
    data: Mapping[str, Any] = field(default_factory=dict)
    skew_us: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Keep read-only copies of the mappings the caller passed."""
        object.__setattr__(self, "frames", MappingProxyType(dict(self.frames)))
        object.__setattr__(self, "data", MappingProxyType(dict(self.data)))
        object.__setattr__(self, "skew_us", MappingProxyType(dict(self.skew_us)))


@dataclass(frozen=True)
class SyncStats:
    """What a synchronizer's input came to.

    Every count runs from the synchronizer's creation; :meth:`InputSynchronizer.reset`
    keeps them.

    Attributes:
        pushed: Items pushed, on every track.
        dropped: Items dropped by a full ring to make room for a newer one,
            including one older than everything a full ring holds, dropped on
            arrival.
        taken: Sets handed out by :meth:`InputSynchronizer.take`.
        skipped: Complete sets passed over because a newer complete set was
            taken first.
        trimmed: Items discarded by a take because their stamp was not newer
            than both the set's stamp and the item the set used on their
            track, the items of that set included.
        resets: Calls to :meth:`InputSynchronizer.reset`.
        buffered: Items each track holds now, keyed by track name. Read-only.
    """

    pushed: int = 0
    dropped: int = 0
    taken: int = 0
    skipped: int = 0
    trimmed: int = 0
    resets: int = 0
    buffered: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Keep a read-only copy of the per-track counts."""
        object.__setattr__(self, "buffered", MappingProxyType(dict(self.buffered)))


class _Ring:
    """The newest items of one track, ordered by stamp, at most ``size`` of them."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.stamps: list[int] = []
        self.items: list[Any] = []

    def __len__(self) -> int:
        return len(self.stamps)

    def push(self, capture_time_us: int, item: Any) -> int:
        """Insert *item* in stamp order and return how many items were dropped."""
        at = bisect.bisect_left(self.stamps, capture_time_us)
        if at < len(self.stamps) and self.stamps[at] == capture_time_us:
            self.items[at] = item
            return 0
        if len(self.stamps) < self.size:
            self.stamps.insert(at, capture_time_us)
            self.items.insert(at, item)
            return 0
        if at == 0:
            return 1
        del self.stamps[0], self.items[0]
        self.stamps.insert(at - 1, capture_time_us)
        self.items.insert(at - 1, item)
        return 1

    def nearest(self, capture_time_us: int, tolerance_us: int, after_us: int | None) -> int | None:
        """Return where the item closest to *capture_time_us* is, or ``None``.

        Only items stamped within *tolerance_us* of it, and newer than
        *after_us* when given, are candidates; of two equally close, the newer
        one wins.
        """
        low = bisect.bisect_left(self.stamps, capture_time_us - tolerance_us)
        high = bisect.bisect_right(self.stamps, capture_time_us + tolerance_us)
        best: int | None = None
        for at in range(low, high):
            if after_us is not None and self.stamps[at] <= after_us:
                continue
            distance = abs(self.stamps[at] - capture_time_us)
            if best is None or distance <= abs(self.stamps[best] - capture_time_us):
                best = at
        return best

    def trim(self, through_us: int) -> int:
        """Discard every item stamped *through_us* or older and return how many."""
        cut = bisect.bisect_right(self.stamps, through_us)
        del self.stamps[:cut], self.items[:cut]
        return cut

    def clear(self) -> None:
        self.stamps.clear()
        self.items.clear()


class InputSynchronizer:
    """Hand out the newest capture whose every track has arrived, joined by stamp.

    Each track keeps its newest ``buffer`` items in a ring ordered by stamp. An
    item whose stamp the ring already holds replaces the one held. When a ring
    is full, its oldest item is dropped; an item older than everything a full
    ring holds is dropped on arrival.

    :meth:`take` looks at the stamps on the reference track, newest first, and
    hands out the first one every other track can match: each other track
    gives its item closest to that stamp, at most ``tolerance_us`` away on
    either side, and of two equally close the newer. The set's stamp is the
    reference item's, and :attr:`InputSet.skew_us` says how far each track's
    item is from it. Only a set newer than the last one taken is handed out,
    and on each track only an item newer than the one the last set used, so a
    capture reaches the policy at most once and never after a newer one.
    Taking a set discards, on every track, the items stamped at or before the
    set's stamp or the item it used there, whichever is newer.

    A track can run at most ``buffer`` captures ahead of the slowest one. If
    the robot state, say, arrives more than ``buffer`` captures before the
    camera frames of the same capture, its item is dropped before they arrive
    and that capture never joins: :meth:`take` keeps returning ``None`` while
    the lag lasts, and the only sign is :attr:`SyncStats.dropped` rising.

    Items are kept as pushed, without copying or checking them.

    Not thread-safe: it lives on the model's event loop and is touched only
    there.

    Args:
        tracks: The camera tracks, whose items land in :attr:`InputSet.frames`.
        data_tracks: The data tracks, such as the robot state, whose items land
            in :attr:`InputSet.data`. Empty by default.
        reference: The track whose stamps define the captures, one of
            ``tracks`` or ``data_tracks``. Defaults to the first camera track,
            or the first data track when there is no camera track.
        buffer: How many items each track keeps, and so how many captures a
            track can run ahead of the slowest one and still join. At least 1.
            Defaults to :data:`SYNC_BUFFER_SIZE`.
        tolerance_us: How far, in microseconds and on either side, a track's
            stamp may be from the reference stamp and still join its set. At
            least 0. Defaults to 0: the stamps must be equal.

    Raises:
        ValueError: There is no track at all, a track name appears twice,
            ``reference`` is not one of the tracks, ``buffer`` is less than
            1, or ``tolerance_us`` is negative.
    """

    def __init__(
        self,
        tracks: Sequence[str],
        data_tracks: Sequence[str] = (),
        reference: str | None = None,
        buffer: int = SYNC_BUFFER_SIZE,
        tolerance_us: int = 0,
    ) -> None:
        """Create a synchronizer with an empty ring per track."""
        if isinstance(tracks, str) or isinstance(data_tracks, str):
            raise ValueError("tracks and data_tracks are sequences of track names, not one string")
        self._tracks = tuple(tracks)
        self._data_tracks = tuple(data_tracks)
        names = self._tracks + self._data_tracks
        if not names:
            raise ValueError("an input synchronizer needs at least one track")
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"track names must be distinct, got {repeated} more than once")
        if reference is None:
            reference = names[0]
        if reference not in names:
            raise ValueError(
                f"the reference track {reference!r} is not one of the tracks {list(names)}"
            )
        if buffer < 1:
            raise ValueError(f"each track keeps at least 1 item, got buffer={buffer}")
        if tolerance_us < 0:
            raise ValueError(f"the tolerance is at least 0, got tolerance_us={tolerance_us}")
        self._reference = reference
        self._buffer = buffer
        self._tolerance_us = tolerance_us
        self._rings = {name: _Ring(buffer) for name in names}
        self._last_taken: int | None = None
        self._last_used: dict[str, int] = {}
        self._pushed = 0
        self._dropped = 0
        self._taken = 0
        self._skipped = 0
        self._trimmed = 0
        self._resets = 0

    @property
    def tracks(self) -> tuple[str, ...]:
        """The camera tracks, in the order they were given."""
        return self._tracks

    @property
    def data_tracks(self) -> tuple[str, ...]:
        """The data tracks, in the order they were given."""
        return self._data_tracks

    @property
    def reference(self) -> str:
        """The track whose stamps define the captures."""
        return self._reference

    @property
    def buffer(self) -> int:
        """The most items each track keeps."""
        return self._buffer

    @property
    def tolerance_us(self) -> int:
        """How far, in microseconds, a track's stamp may be from the reference stamp."""
        return self._tolerance_us

    def push(self, track: str, capture_time_us: int, item: Any) -> None:
        """Hold *item* on *track* under its capture stamp.

        Args:
            track: One of the synchronizer's tracks.
            capture_time_us: The item's capture stamp, in microseconds on the
                robot's clock.
            item: The frame or data, kept as is.

        Raises:
            KeyError: *track* is not one of the synchronizer's tracks.
        """
        ring = self._rings.get(track)
        if ring is None:
            raise KeyError(f"unknown track {track!r}, expected one of {list(self._rings)}")
        self._pushed += 1
        self._dropped += ring.push(capture_time_us, item)

    def take(self) -> InputSet | None:
        """Return the newest complete set newer than the last one taken, or ``None``.

        A set handed out discards, on every track, the items stamped at or
        before the set's stamp or the item it used there, whichever is newer,
        and complete sets older than it count as skipped. ``None`` changes
        nothing.
        """
        reference = self._rings[self._reference]
        for at in range(len(reference) - 1, -1, -1):
            stamp = reference.stamps[at]
            if self._last_taken is not None and stamp <= self._last_taken:
                return None
            joined = self._join(stamp)
            if joined is None:
                continue
            self._skipped += sum(
                1
                for older in reference.stamps[:at]
                if (self._last_taken is None or older > self._last_taken)
                and self._join(older) is not None
            )
            for name, ring in self._rings.items():
                self._trimmed += ring.trim(max(stamp, joined[name][0]))
            self._last_taken = stamp
            self._last_used = {name: used for name, (used, _) in joined.items()}
            self._taken += 1
            return InputSet(
                capture_time_us=stamp,
                frames={name: joined[name][1] for name in self._tracks},
                data={name: joined[name][1] for name in self._data_tracks},
                skew_us={name: used - stamp for name, (used, _) in joined.items()},
            )
        return None

    def reset(self) -> None:
        """Drop every held item and forget the last set taken, keeping the counts.

        After a reset, any stamp can be handed out again, older ones included.
        """
        for ring in self._rings.values():
            ring.clear()
        self._last_taken = None
        self._last_used = {}
        self._resets += 1

    def stats(self) -> SyncStats:
        """Return the counts since the synchronizer was created."""
        return SyncStats(
            pushed=self._pushed,
            dropped=self._dropped,
            taken=self._taken,
            skipped=self._skipped,
            trimmed=self._trimmed,
            resets=self._resets,
            buffered={name: len(ring) for name, ring in self._rings.items()},
        )

    def _join(self, stamp: int) -> dict[str, tuple[int, Any]] | None:
        """Return the stamp and item each track matches *stamp* with, or ``None`` if one can't."""
        joined: dict[str, tuple[int, Any]] = {}
        for name, ring in self._rings.items():
            at = ring.nearest(stamp, self._tolerance_us, self._last_used.get(name))
            if at is None:
                return None
            joined[name] = (ring.stamps[at], ring.items[at])
        return joined
