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

A track that has no item for a capture is late. With a ``deadline_us``, the
capture waits for it until ``deadline_us`` after the reference item arrived,
measured on the runtime's clock, and then ``on_late`` decides::

    sync = InputSynchronizer(
        tracks=("scene", "wrist"), deadline_us=20_000, on_late="repeat_last"
    )
    sync.push("scene", 1_000, "s1")
    sync.push("wrist", 1_000, "w1")
    sync.take()  # InputSet(capture_time_us=1000, frames={"scene": "s1", "wrist": "w1"})
    sync.push("scene", 2_000, "s2")
    sync.take()  # None: wrist may still come
    # 20 ms later, still no wrist frame stamped 2000:
    sync.take()  # InputSet(capture_time_us=2000, frames={"scene": "s2", "wrist": "w1"},
    #                       repeated={"wrist"})

With ``on_late="partial"`` that set holds no ``wrist`` item and lists it in
:attr:`InputSet.missing`; with ``on_late="drop"`` the capture is discarded and
nothing is handed out for it.

With ``check_stamps=True`` the stamps of each track must increase: an item
stamped at or before the newest one its track holds is stale and dropped::

    sync = InputSynchronizer(tracks=("scene",), check_stamps=True)
    sync.push("scene", 2_000, "s2")  # "kept"
    sync.push("scene", 1_000, "s1")  # "stale": dropped

A new clock, as a robot that connects again brings, starts with :meth:`reset`.
"""

from __future__ import annotations

import bisect
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, get_args

SYNC_BUFFER_SIZE = 8
"""How many items each track keeps by default: a quarter of a second at 30 Hz."""

OnLate = Literal["repeat_last", "partial", "drop"]
"""What a capture does with its late tracks once their deadline has passed.

``repeat_last`` gives each late track the item it gave the last set handed out
again, ``partial`` hands the set out without them, and ``drop`` discards the
capture.
"""

ON_LATE: tuple[str, ...] = get_args(OnLate)
"""Every value ``on_late`` accepts."""

Pushed = Literal["kept", "stale"]
"""What :meth:`InputSynchronizer.push` did with an item.

``kept`` means it is held, or was dropped by a full ring as any item can be;
``stale`` means it was dropped for a stamp not newer than its track's newest.
"""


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
            when the set was built without it. A repeated track's skew is
            that of the item repeated, so it can exceed the tolerance; a
            missing track has none.
        repeated: The late tracks whose item is the one they gave the last
            set handed out, repeated because nothing arrived in time. Empty
            unless ``on_late`` is ``repeat_last``.
        missing: The late tracks the set holds no item for. Empty unless
            ``on_late`` is ``partial``.
    """

    capture_time_us: int
    frames: Mapping[str, Any]
    data: Mapping[str, Any] = field(default_factory=dict)
    skew_us: Mapping[str, int] = field(default_factory=dict)
    repeated: frozenset[str] = frozenset()
    missing: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        """Keep read-only copies of the mappings and sets the caller passed."""
        object.__setattr__(self, "frames", MappingProxyType(dict(self.frames)))
        object.__setattr__(self, "data", MappingProxyType(dict(self.data)))
        object.__setattr__(self, "skew_us", MappingProxyType(dict(self.skew_us)))
        object.__setattr__(self, "repeated", frozenset(self.repeated))
        object.__setattr__(self, "missing", frozenset(self.missing))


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
        late: Sets handed out with at least one late track, repeated or
            missing; they count in ``taken`` too.
        late_dropped: Captures discarded because a track was late past the
            deadline: every one with ``on_late="drop"``, and with
            ``"repeat_last"`` one whose late track had nothing to repeat.
        stale: Items dropped on arrival because ``check_stamps`` is on and
            their stamp was not newer than the newest one pushed on their
            track. They count in ``pushed`` too.
        cuts: Calls to :meth:`InputSynchronizer.cut`. They do not count in
            ``resets``.
        buffered: Items each track holds now, keyed by track name. Read-only.
    """

    pushed: int = 0
    dropped: int = 0
    taken: int = 0
    skipped: int = 0
    trimmed: int = 0
    resets: int = 0
    late: int = 0
    late_dropped: int = 0
    stale: int = 0
    cuts: int = 0
    buffered: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Keep a read-only copy of the per-track counts."""
        object.__setattr__(self, "buffered", MappingProxyType(dict(self.buffered)))


class _Ring:
    """The newest items of one track, ordered by stamp, at most ``size`` of them.

    Each item keeps when it arrived, in seconds on the runtime's clock.
    """

    def __init__(self, size: int) -> None:
        self.size = size
        self.stamps: list[int] = []
        self.items: list[Any] = []
        self.arrivals: list[float] = []

    def __len__(self) -> int:
        return len(self.stamps)

    def push(self, capture_time_us: int, item: Any, arrived_at: float) -> int:
        """Insert *item* in stamp order and return how many items were dropped.

        An item replacing one with the same stamp keeps the first one's arrival.
        """
        at = bisect.bisect_left(self.stamps, capture_time_us)
        if at < len(self.stamps) and self.stamps[at] == capture_time_us:
            self.items[at] = item
            return 0
        if len(self.stamps) < self.size:
            self.stamps.insert(at, capture_time_us)
            self.items.insert(at, item)
            self.arrivals.insert(at, arrived_at)
            return 0
        if at == 0:
            return 1
        del self.stamps[0], self.items[0], self.arrivals[0]
        self.stamps.insert(at - 1, capture_time_us)
        self.items.insert(at - 1, item)
        self.arrivals.insert(at - 1, arrived_at)
        return 1

    def remove(self, at: int) -> None:
        """Discard the item at *at*."""
        del self.stamps[at], self.items[at], self.arrivals[at]

    def nearest(
        self,
        capture_time_us: int,
        tolerance_us: int,
        after_us: int | None,
        arrived_by: Callable[[float], bool] | None = None,
    ) -> int | None:
        """Return where the item closest to *capture_time_us* is, or ``None``.

        Only items stamped within *tolerance_us* of it, newer than *after_us*
        when given, and whose arrival *arrived_by* accepts when given, are
        candidates; of two equally close, the newer one wins.
        """
        low = bisect.bisect_left(self.stamps, capture_time_us - tolerance_us)
        high = bisect.bisect_right(self.stamps, capture_time_us + tolerance_us)
        best: int | None = None
        for at in range(low, high):
            if after_us is not None and self.stamps[at] <= after_us:
                continue
            if arrived_by is not None and not arrived_by(self.arrivals[at]):
                continue
            distance = abs(self.stamps[at] - capture_time_us)
            if best is None or distance <= abs(self.stamps[best] - capture_time_us):
                best = at
        return best

    def trim(self, through_us: int) -> int:
        """Discard every item stamped *through_us* or older and return how many."""
        cut = bisect.bisect_right(self.stamps, through_us)
        del self.stamps[:cut], self.items[:cut], self.arrivals[:cut]
        return cut

    def clear(self) -> None:
        self.stamps.clear()
        self.items.clear()
        self.arrivals.clear()


@dataclass(frozen=True, slots=True)
class _Join:
    """What each track gives one capture: its stamp and item, and which tracks were late."""

    items: dict[str, tuple[int, Any]]
    repeated: frozenset[str] = frozenset()
    missing: frozenset[str] = frozenset()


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

    A track that cannot match a reference stamp is late for that capture.
    Without a ``deadline_us`` a capture waits for its late tracks for as long
    as the reference ring holds it. With one, it waits until ``deadline_us``
    after its reference item arrived; from then on, ``on_late`` decides:
    ``repeat_last`` hands the set out with each late track's item from the
    last set handed out, listed in :attr:`InputSet.repeated`, or discards the
    capture when a late track has given no set anything since the
    synchronizer was created or reset; ``partial`` hands it out without the
    late tracks, listed in :attr:`InputSet.missing`; ``drop`` discards it. A
    track that arrives after the deadline is not waited for, and its late
    item does not compete with an on-time one: within ``tolerance_us`` a
    track joins with its closest item that arrived by the deadline. Waiting is
    measured from arrivals on the runtime's ``clock``; the robot's stamps are
    only compared with each other, never with the runtime's clock. A capture
    still waiting does not hold back an older one that is complete or past
    its deadline, and the newest capture that can be handed out wins, as with
    complete sets.

    With ``check_stamps`` on, the stamps of each track must increase. An item
    stamped at or before the newest item pushed on its track since the
    synchronizer was created or reset, or at or before the newest stamp any
    track pushed before the last :meth:`cut`, is stale: it is dropped on
    arrival and counted, however far back it is. A robot that connects again
    brings a new clock, so its owner resets the synchronizer then.
    With it off, the default, stamps may arrive in any order, and an item
    whose stamp its ring holds replaces the one held.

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
        deadline_us: How long, in microseconds on the runtime's clock after
            a reference item arrived, its capture waits for late tracks. At
            least 0. Defaults to ``None``: it waits for as long as the
            reference ring holds it, and ``on_late`` never applies.
        on_late: What a capture does with its late tracks once the deadline
            has passed: ``"repeat_last"``, ``"partial"`` or ``"drop"`` (see
            :data:`OnLate`). Defaults to ``"drop"``.
        clock: The runtime's clock, in seconds, read when an item is pushed
            without an arrival time and on every :meth:`take`. Defaults to
            :func:`time.monotonic`.
        check_stamps: Whether to drop stale stamps. Defaults to ``False``.

    Raises:
        ValueError: There is no track at all, a track name appears twice,
            ``reference`` is not one of the tracks, ``buffer`` is less than
            1, ``tolerance_us`` or ``deadline_us`` is negative, or
            ``on_late`` is not one of :data:`ON_LATE`.
    """

    def __init__(
        self,
        tracks: Sequence[str],
        data_tracks: Sequence[str] = (),
        reference: str | None = None,
        buffer: int = SYNC_BUFFER_SIZE,
        tolerance_us: int = 0,
        deadline_us: int | None = None,
        on_late: OnLate = "drop",
        clock: Callable[[], float] = time.monotonic,
        check_stamps: bool = False,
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
        if deadline_us is not None and deadline_us < 0:
            raise ValueError(f"the deadline is at least 0, got deadline_us={deadline_us}")
        if on_late not in ON_LATE:
            raise ValueError(f"on_late must be one of {list(ON_LATE)}, got {on_late!r}")
        self._reference = reference
        self._buffer = buffer
        self._tolerance_us = tolerance_us
        self._deadline_us = deadline_us
        self._on_late: OnLate = on_late
        self._clock = clock
        self._check_stamps = check_stamps
        self._rings = {name: _Ring(buffer) for name in names}
        self._last_taken: int | None = None
        self._last_used: dict[str, int] = {}
        self._last_items: dict[str, tuple[int, Any]] = {}
        self._newest: dict[str, int] = {}
        self._floor: int | None = None
        self._pushed = 0
        self._dropped = 0
        self._taken = 0
        self._skipped = 0
        self._trimmed = 0
        self._resets = 0
        self._late = 0
        self._late_dropped = 0
        self._stale = 0
        self._cuts = 0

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

    @property
    def deadline_us(self) -> int | None:
        """How long, in microseconds after its reference item arrived, a capture waits."""
        return self._deadline_us

    @property
    def on_late(self) -> OnLate:
        """What a capture does with its late tracks once the deadline has passed."""
        return self._on_late

    @property
    def check_stamps(self) -> bool:
        """Whether stale stamps are dropped."""
        return self._check_stamps

    def push(
        self, track: str, capture_time_us: int, item: Any, arrived_at: float | None = None
    ) -> Pushed:
        """Hold *item* on *track* under its capture stamp.

        With ``check_stamps`` on, a stale item is dropped instead.

        Args:
            track: One of the synchronizer's tracks.
            capture_time_us: The item's capture stamp, in microseconds on the
                robot's clock.
            item: The frame or data, kept as is.
            arrived_at: When the item reached the runtime, in seconds on the
                synchronizer's clock. Defaults to the clock's reading now.

        Returns:
            What became of the item: ``"kept"`` or ``"stale"`` (see
            :data:`Pushed`). Always ``"kept"`` with ``check_stamps`` off.

        Raises:
            KeyError: *track* is not one of the synchronizer's tracks.
        """
        ring = self._rings.get(track)
        if ring is None:
            raise KeyError(f"unknown track {track!r}, expected one of {list(self._rings)}")
        if arrived_at is None:
            arrived_at = self._clock()
        self._pushed += 1
        if self._check_stamps:
            last = self._newest.get(track)
            if (last is not None and capture_time_us <= last) or (
                self._floor is not None and capture_time_us <= self._floor
            ):
                self._stale += 1
                return "stale"
            self._newest[track] = capture_time_us
        self._dropped += ring.push(capture_time_us, item, arrived_at)
        return "kept"

    def take(self) -> InputSet | None:
        """Return the newest set newer than the last one taken, or ``None``.

        The set is complete, or past its deadline and filled as ``on_late``
        says. A set handed out discards, on every track, the items stamped at
        or before the set's stamp or the item it used there, whichever is
        newer, and the older sets that could have been handed out count as
        skipped. A capture discarded by ``on_late`` loses its reference item
        and counts in :attr:`SyncStats.late_dropped`, even when nothing is
        handed out; otherwise ``None`` changes nothing.
        """
        now = self._clock()
        reference = self._rings[self._reference]
        at = len(reference) - 1
        while at >= 0:
            stamp = reference.stamps[at]
            if self._last_taken is not None and stamp <= self._last_taken:
                return None
            joined = self._resolve(stamp, reference.arrivals[at], now)
            if joined == "drop":
                reference.remove(at)
                self._late_dropped += 1
            if not isinstance(joined, _Join):
                at -= 1
                continue
            self._skipped += sum(
                1
                for older, arrived in zip(
                    reference.stamps[:at], reference.arrivals[:at], strict=True
                )
                if (self._last_taken is None or older > self._last_taken)
                and isinstance(self._resolve(older, arrived, now), _Join)
            )
            return self._hand_out(stamp, joined)
        return None

    def ready(self, after_us: int | None = None) -> list[InputSet]:
        """Return every set that could be handed out now, oldest first, without taking one.

        Each is the set :meth:`take` would hand out for its capture were it
        the newest: complete, or past its deadline and filled as ``on_late``
        says. Nothing changes: no item is discarded, no count moves, and a
        capture ``on_late`` would discard stays held. Lets an owner see every
        capture that completes, also those a later :meth:`take` skips.

        Args:
            after_us: Only sets stamped after it are returned. ``None`` returns
                every set newer than the last one taken.
        """
        now = self._clock()
        reference = self._rings[self._reference]
        sets: list[InputSet] = []
        for stamp, arrived in zip(reference.stamps, reference.arrivals, strict=True):
            if (self._last_taken is not None and stamp <= self._last_taken) or (
                after_us is not None and stamp <= after_us
            ):
                continue
            joined = self._resolve(stamp, arrived, now)
            if isinstance(joined, _Join):
                sets.append(_input_set(self._tracks, self._data_tracks, stamp, joined))
        return sets

    def reset(self) -> None:
        """Drop every held item and forget the last set taken, keeping the counts.

        After a reset, any stamp can be handed out again, older ones included,
        and with ``check_stamps`` on, any stamp is fresh on every track.
        """
        self._clear()
        self._resets += 1

    def cut(self) -> None:
        """Drop every held item and what ``repeat_last`` would repeat, keeping the stamps seen.

        A cut separates what was pushed before it from what comes after, as
        between two episodes: no set handed out after it holds an item pushed
        before it, and with ``on_late="repeat_last"`` a late track has nothing
        to repeat until a set after the cut gives it an item. Unlike
        :meth:`reset`, the last set taken and the stamps seen are kept, so
        nothing stamped at or before the last set taken is handed out after
        the cut, and with ``check_stamps`` on, an item stamped at or before
        the newest stamp any track pushed before the cut is stale: a capture
        taken before the cut that arrives after it, even on a track that
        lagged behind the others, never joins a set. A :meth:`reset` forgets
        that bound. Counted in :attr:`SyncStats.cuts`.
        """
        for ring in self._rings.values():
            ring.clear()
        self._last_items = {}
        if self._newest:
            self._floor = max(self._newest.values())
        self._cuts += 1

    def stats(self) -> SyncStats:
        """Return the counts since the synchronizer was created."""
        return SyncStats(
            pushed=self._pushed,
            dropped=self._dropped,
            taken=self._taken,
            skipped=self._skipped,
            trimmed=self._trimmed,
            resets=self._resets,
            late=self._late,
            late_dropped=self._late_dropped,
            stale=self._stale,
            cuts=self._cuts,
            buffered={name: len(ring) for name, ring in self._rings.items()},
        )

    def _clear(self) -> None:
        """Drop every held item and forget the last set taken and the newest stamps."""
        for ring in self._rings.values():
            ring.clear()
        self._last_taken = None
        self._last_used = {}
        self._last_items = {}
        self._newest = {}
        self._floor = None

    def _resolve(
        self, stamp: int, arrived_at: float, now: float
    ) -> _Join | Literal["wait", "drop"]:
        """Return what each track gives the capture *stamp*, or whether it waits or is dropped.

        Only arrivals and *now*, all on the runtime's clock, decide whether the
        deadline has passed, counted in whole microseconds from the arrival of
        the capture's reference item. An item that arrived after the deadline
        is late for this capture even when it is held when the capture is
        resolved, and never takes the place of an on-time item: a track
        joins with its closest item that arrived in time, and is late only
        when it has none.
        """
        items: dict[str, tuple[int, Any]] = {}
        late: list[str] = []

        def on_time(at: float) -> bool:
            return not self._arrived_late(arrived_at, at)

        for name, ring in self._rings.items():
            at = ring.nearest(
                stamp,
                self._tolerance_us,
                self._last_used.get(name),
                None if name == self._reference else on_time,
            )
            if at is None:
                late.append(name)
            else:
                items[name] = (ring.stamps[at], ring.items[at])
        if not late:
            return _Join(items)
        if not self._past_deadline(arrived_at, now):
            return "wait"
        if self._on_late == "partial":
            return _Join(items, missing=frozenset(late))
        if self._on_late == "repeat_last" and all(name in self._last_items for name in late):
            items.update({name: self._last_items[name] for name in late})
            return _Join(items, repeated=frozenset(late))
        return "drop"

    def _arrived_late(self, arrived_at: float, at: float) -> bool:
        """Return whether an item that reached the runtime at *at* came after the deadline.

        An item that arrives exactly at the deadline, or with the reference
        item itself under a zero deadline, is on time.
        """
        return (
            self._deadline_us is not None
            and round((at - arrived_at) * 1_000_000) > self._deadline_us
        )

    def _past_deadline(self, arrived_at: float, at: float) -> bool:
        """Return whether *at* is past the deadline of a capture whose reference arrived then."""
        return (
            self._deadline_us is not None
            and round((at - arrived_at) * 1_000_000) >= self._deadline_us
        )

    def _hand_out(self, stamp: int, joined: _Join) -> InputSet:
        """Take the set *joined* gives the capture *stamp* and trim every ring behind it."""
        fresh = {name: used for name, used in joined.items.items() if name not in joined.repeated}
        for name, ring in self._rings.items():
            used = fresh.get(name)
            self._trimmed += ring.trim(stamp if used is None else max(stamp, used[0]))
        self._last_taken = stamp
        self._last_used.update({name: used for name, (used, _) in fresh.items()})
        self._last_items.update(fresh)
        self._taken += 1
        if joined.repeated or joined.missing:
            self._late += 1
        return _input_set(self._tracks, self._data_tracks, stamp, joined)


def _input_set(
    tracks: Sequence[str], data_tracks: Sequence[str], stamp: int, joined: _Join
) -> InputSet:
    """Return the set *joined* gives the capture *stamp*."""
    items = joined.items
    return InputSet(
        capture_time_us=stamp,
        frames={name: items[name][1] for name in tracks if name in items},
        data={name: items[name][1] for name in data_tracks if name in items},
        skew_us={name: used - stamp for name, (used, _) in items.items()},
        repeated=joined.repeated,
        missing=joined.missing,
    )
