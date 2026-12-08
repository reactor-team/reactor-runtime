"""Keep the recent frames and states of each track, to give a policy a window of the past.

A policy with a ``history`` above 1 reads, for every camera and for the
state, the item of its capture and the items of the ``history - 1`` instants
before it, one period apart on the robot's clock. The :class:`HistoryWindow`
holds the recent items of each track by stamp and samples them::

    history = HistoryWindow(("scene",), length=3, period_us=100_000)
    history.push("scene", 0, "s0")
    history.push("scene", 100_000, "s1")
    history.window("scene", 200_000, 200_000, "s2")  # ("s0", "s1", "s2")

The window's slot ``k`` (counted back from the capture, which is slot 0) is
the item stamped nearest the instant ``capture_time_us - k * period_us``,
never newer than the item of slot ``k - 1``, and of two equally near the
older: a track faster than the period gives the item nearest each instant,
and a track slower than it repeats its item. A slot whose instant is more
than half a period before the oldest item the track holds, as at the start
of a session, has no item; ``fill`` decides what it holds then.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Sequence
from typing import Any, Literal, get_args

HistoryFill = Literal["pad_oldest", "wait"]
"""What a window holds in the slots that reach back before the track's oldest item.

``pad_oldest`` repeats the oldest item the window found in each of them;
``wait`` gives no window, so the observation waits until the track holds
enough of the past.
"""

HISTORY_FILL: tuple[str, ...] = get_args(HistoryFill)
"""Every value ``history_fill`` accepts."""

HISTORY_MAX_ITEMS = 512
"""The most items a :class:`HistoryWindow` keeps per track by default; a faster track is thinned."""


class _Track:
    """The items of one track, ordered by stamp."""

    def __init__(self) -> None:
        self.stamps: list[int] = []
        self.items: list[Any] = []

    def __len__(self) -> int:
        return len(self.stamps)

    def push(self, capture_time_us: int, item: Any) -> None:
        """Insert *item* in stamp order, replacing the one held under the same stamp."""
        at = bisect.bisect_left(self.stamps, capture_time_us)
        if at < len(self.stamps) and self.stamps[at] == capture_time_us:
            self.items[at] = item
            return
        self.stamps.insert(at, capture_time_us)
        self.items.insert(at, item)

    def thin_to(self, max_items: int) -> None:
        """Thin the track until it holds at most *max_items* items."""
        while len(self.stamps) > max_items:
            self._thin()

    def _thin(self) -> None:
        """Drop the item whose loss leaves the smallest gap, keeping the oldest and newest.

        Dropping an inner item merges the two gaps around it; the smallest
        merged gap goes, the older one on a tie, so a track that arrives faster
        than it can be held keeps items spread evenly over its span. With fewer
        than three items held, the oldest goes.
        """
        stamps = self.stamps
        if len(stamps) < 3:
            del stamps[0], self.items[0]
            return
        drop = min(range(1, len(stamps) - 1), key=lambda at: stamps[at + 1] - stamps[at - 1])
        del stamps[drop], self.items[drop]

    def newest_at_or_before(self, bound_us: int) -> int | None:
        at = bisect.bisect_right(self.stamps, bound_us) - 1
        return None if at < 0 else at

    def keep_from(self, bound_us: int) -> None:
        """Discard every item older than the newest one stamped at or before *bound_us*."""
        at = self.newest_at_or_before(bound_us)
        if at:
            del self.stamps[:at], self.items[:at]

    def clear(self) -> None:
        self.stamps.clear()
        self.items.clear()


class HistoryWindow:
    """Hold the recent items of each track and sample a window of them, one period apart.

    Items are kept as pushed, without copying them; an item whose stamp the
    track already holds replaces the one held. Each push drops, on its
    track, what no window can need for a capture stamped ``lag_us`` before
    the newest item or later, so a track holds about ``length`` periods plus
    ``lag_us`` of items, and never more than ``max_items``. A track that
    arrives faster than that is thinned where it is densest, keeping its
    oldest and newest items, so the span a window needs stays covered and each
    slot gets an item at most the span over ``max_items`` from its instant. A
    capture older than the span finds the slots it needs gone, and fills them
    as ``fill`` says.

    Not thread-safe: it lives on the model's event loop and is touched only
    there.

    Args:
        tracks: The tracks to keep, camera and data alike.
        length: How many slots a window holds, the capture's own included. At
            least 1.
        period_us: The time between two slots, in microseconds on the robot's
            clock. At least 1.
        fill: What the slots before a track's oldest item hold (see
            :data:`HistoryFill`). Defaults to ``"pad_oldest"``.
        lag_us: How far behind a track's newest item, in microseconds, a
            capture may be stamped and still find its whole window. At least
            0. Defaults to 0.
        max_items: The most items each track keeps. At least 1. Defaults to
            :data:`HISTORY_MAX_ITEMS`.

    Raises:
        ValueError: A track name appears twice, ``length``, ``period_us`` or
            ``max_items`` is less than 1, ``lag_us`` is negative, or ``fill``
            is not one of :data:`HISTORY_FILL`.
    """

    def __init__(
        self,
        tracks: Sequence[str],
        length: int,
        period_us: int,
        fill: HistoryFill = "pad_oldest",
        lag_us: int = 0,
        max_items: int = HISTORY_MAX_ITEMS,
    ) -> None:
        """Create a history with no item on any track."""
        names = tuple(tracks)
        if len(set(names)) != len(names):
            raise ValueError(f"track names must be distinct, got {list(names)}")
        if length < 1:
            raise ValueError(f"a window holds at least 1 slot, got length={length}")
        if period_us < 1:
            raise ValueError(f"the period is at least 1 us, got period_us={period_us}")
        if lag_us < 0:
            raise ValueError(f"the lag is at least 0, got lag_us={lag_us}")
        if max_items < 1:
            raise ValueError(f"each track keeps at least 1 item, got max_items={max_items}")
        if fill not in HISTORY_FILL:
            raise ValueError(f"fill must be one of {list(HISTORY_FILL)}, got {fill!r}")
        self._length = length
        self._period_us = period_us
        self._fill: HistoryFill = fill
        self._lag_us = lag_us
        self._max_items = max_items
        self._tracks = {name: _Track() for name in names}

    @property
    def length(self) -> int:
        """How many slots a window holds."""
        return self._length

    @property
    def period_us(self) -> int:
        """The time between two slots, in microseconds."""
        return self._period_us

    @property
    def fill(self) -> HistoryFill:
        """What the slots before a track's oldest item hold."""
        return self._fill

    def push(self, track: str, capture_time_us: int, item: Any) -> None:
        """Keep *item* on *track* under its capture stamp.

        Raises:
            KeyError: *track* is not one of the history's tracks.
        """
        held = self._track(track)
        held.push(capture_time_us, item)
        held.keep_from(self._oldest_needed(held.stamps[-1] - self._lag_us))
        held.thin_to(self._max_items)

    def window(
        self,
        track: str,
        capture_time_us: int,
        stamp_us: int,
        item: Any,
        fits: Callable[[Any, Any], bool] | None = None,
    ) -> tuple[Any, ...] | None:
        """Return the window of *track* for the capture *capture_time_us*, oldest first.

        Args:
            track: One of the history's tracks.
            capture_time_us: The capture's stamp, which the slots count back
                from.
            stamp_us: The stamp of the item the capture gave *track*.
            item: That item, which fills the newest slot.
            fits: Whether an older item may share a window with *item*, as
                ``fits(older, item)``. A slot whose item does not fit, and
                every slot before it, is filled as one before the track's
                oldest item. Every item fits by default.

        Returns:
            ``length`` items, the last one *item*, or ``None`` when a slot
            reaches back before the track's oldest item and ``fill`` is
            ``"wait"``.

        Raises:
            KeyError: *track* is not one of the history's tracks.
        """
        held = self._track(track)
        slots = [item]
        newest = stamp_us
        for k in range(1, self._length):
            at = self._nearest(held, capture_time_us - k * self._period_us, newest)
            if at is None or (fits is not None and not fits(held.items[at], item)):
                break
            slots.append(held.items[at])
            newest = held.stamps[at]
        if len(slots) < self._length:
            if self._fill == "wait":
                return None
            slots.extend([slots[-1]] * (self._length - len(slots)))
        slots.reverse()
        return tuple(slots)

    def reset(self) -> None:
        """Drop every item held."""
        for held in self._tracks.values():
            held.clear()

    def held(self) -> int:
        """Return how many items every track holds together."""
        return sum(len(held) for held in self._tracks.values())

    def _nearest(self, held: _Track, instant_us: int, newest_us: int) -> int | None:
        """Return where the item nearest *instant_us*, stamped at most *newest_us*, is.

        Of two equally near, the older wins. ``None`` when every item is
        newer than *newest_us* or more than half a period after the instant.
        """
        limit = min(instant_us + self._period_us // 2, newest_us)
        before = held.newest_at_or_before(min(instant_us, newest_us))
        after = 0 if before is None else before + 1
        has_after = after < len(held.stamps) and held.stamps[after] <= limit
        if before is None:
            return after if has_after else None
        if not has_after:
            return before
        if held.stamps[after] - instant_us < instant_us - held.stamps[before]:
            return after
        return before

    def _oldest_needed(self, capture_time_us: int) -> int:
        """Return the instant of the oldest slot of a window for *capture_time_us*."""
        return capture_time_us - (self._length - 1) * self._period_us

    def _track(self, track: str) -> _Track:
        held = self._tracks.get(track)
        if held is None:
            raise KeyError(f"unknown track {track!r}, expected one of {list(self._tracks)}")
        return held
