"""The local upload store.

A standalone runtime accepts a client's files directly over HTTP rather than
through a platform object store. The store is the in-memory, session-scoped home
for those bytes: a slot is reserved when the client announces a file, the bytes
arrive on a later request, and the runtime reads them back when a command or an
out-of-band notification references the slot.

The store is also the upload boundary the model never crosses. A slot keeps the
``upload_id`` the client addresses it by and the size it declared — runtime-only
metadata — while :meth:`UploadStore.fetch` hands back only an
:class:`~reactor_runtime.core.model.UploadedFile`, the name, mime type, and
bytes a handler needs.
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from dataclasses import dataclass

from reactor_runtime.core import UploadedFile

UploadId = str
"""The identifier a client uses to reference an uploaded file."""


class UploadError(Exception):
    """Base for an upload operation the store cannot satisfy."""


class UnknownUploadError(UploadError):
    """No completed slot exists for the referenced upload id.

    Raised when an id names no slot at all, or names a slot whose bytes have not
    been written yet.
    """


class UploadAlreadyCompleteError(UploadError):
    """The slot already holds bytes, so a second write is refused."""


class UploadSizeMismatchError(UploadError):
    """The bytes written do not match the size the slot was created with."""


class UploadIdTakenError(UploadError):
    """A slot is already reserved under the requested upload id."""


@dataclass
class _Slot:
    """A reserved upload — runtime-only metadata, plus the bytes once written.

    The internal wrapper that retains the ``upload_id`` and declared ``size`` the
    model never needs; :meth:`UploadStore.fetch` strips it to an
    :class:`~reactor_runtime.core.model.UploadedFile`.

    Attributes:
        upload_id: The id the client references this slot by.
        name: Original file name.
        mime_type: Declared content type.
        size: The byte count the slot was created with, enforced on write.
        data: The written bytes, or ``None`` until they arrive.
    """

    upload_id: UploadId
    name: str
    mime_type: str
    size: int
    data: bytes | None = None


class UploadStore:
    """An in-memory, session-scoped store of client-uploaded files.

    Uploads are two-step: :meth:`create_slot` reserves a slot from the announced
    metadata and returns its id, then :meth:`put` writes the bytes for that id.
    :meth:`fetch` reads a completed slot back as the model-facing view. The store
    holds bytes for the life of a session so the same upload can be referenced
    more than once; :meth:`clear` drops everything when the session ends.
    """

    def __init__(self) -> None:
        """Start an empty store with no reserved slots."""
        self._slots: dict[UploadId, _Slot] = {}
        # One event per upload id, set (and replaced) whenever something a
        # waiting fetch cares about happens: the bytes complete, a part of them
        # arrives, or the store is cleared. A fetch re-checks the slot each time
        # its event fires, so a reference that arrives before the bytes waits
        # for them rather than failing: a client references an upload over the
        # data channel while its bytes are still being delivered on a separate
        # request, and the two races are won either way.
        self._activity: dict[UploadId, asyncio.Event] = {}
        # Advanced by clear(), so a fetch that started before it gives up at once.
        self._epoch = 0
        # When each upload id last made progress, on the event loop's monotonic
        # clock. A fetch measures its idle time from this, so a part that arrives
        # in the same loop step as the wait's deadline still counts.
        self._progress_at: dict[UploadId, float] = {}

    def create_slot(
        self, name: str, mime_type: str, size: int, upload_id: UploadId | None = None
    ) -> UploadId:
        """Reserve a slot for an announced file and return its upload id.

        The id is minted here by default. A caller that must address the slot by
        an id it already holds may pass *upload_id* to reserve that exact id
        instead, so a later reference to it resolves to these bytes.

        Args:
            name: Original file name.
            mime_type: Declared content type.
            size: The exact byte count the later write must match.
            upload_id: The id to reserve the slot under; minted when omitted.

        Returns:
            The upload id the slot is reserved under -- the supplied one, or a
            freshly minted one when none was given.

        Raises:
            UploadIdTakenError: If *upload_id* is already reserved.
        """
        if upload_id is None:
            upload_id = uuid.uuid4().hex
        elif upload_id in self._slots:
            raise UploadIdTakenError(upload_id)
        self._slots[upload_id] = _Slot(
            upload_id=upload_id, name=name, mime_type=mime_type, size=size
        )
        return upload_id

    def expected_size(self, upload_id: UploadId) -> int:
        """Return the exact byte count a reserved slot's write must match.

        Lets an ingress reject a write whose declared length is wrong before it
        reads the body, rather than buffering the bytes only to fail them in
        :meth:`put`.

        Args:
            upload_id: The slot's id, from :meth:`create_slot`.

        Returns:
            The byte count the slot was created with.

        Raises:
            UnknownUploadError: If no slot exists for *upload_id*.
            UploadAlreadyCompleteError: If the slot already holds bytes.
        """
        slot = self._slots.get(upload_id)
        if slot is None:
            raise UnknownUploadError(upload_id)
        if slot.data is not None:
            raise UploadAlreadyCompleteError(upload_id)
        return slot.size

    def put(self, upload_id: UploadId, data: bytes) -> None:
        """Store the bytes for a previously reserved slot.

        Args:
            upload_id: The slot's id, from :meth:`create_slot`.
            data: The file's bytes; their length must equal the slot's size.

        Raises:
            UnknownUploadError: If no slot exists for *upload_id*.
            UploadAlreadyCompleteError: If the slot already holds bytes.
            UploadSizeMismatchError: If *data* is not the slot's declared size.
        """
        slot = self._slots.get(upload_id)
        if slot is None:
            raise UnknownUploadError(upload_id)
        if slot.data is not None:
            raise UploadAlreadyCompleteError(upload_id)
        if len(data) != slot.size:
            raise UploadSizeMismatchError(f"expected {slot.size} bytes, got {len(data)}")
        slot.data = data
        self._progress_at.pop(upload_id, None)
        self._signal(upload_id)

    def note_progress(self, upload_id: UploadId) -> None:
        """Record that a part of a reserved slot's bytes has arrived.

        A write that streams its body calls this for each part it reads. A
        :meth:`fetch` waiting on the slot then starts its wait again, so a large
        file that keeps arriving is not given up on while it is still in
        transit. A call for an id with no reserved slot does nothing.

        Args:
            upload_id: The slot's id, from :meth:`create_slot`.
        """
        if upload_id in self._slots:
            self._progress_at[upload_id] = asyncio.get_running_loop().time()
            self._signal(upload_id)

    async def fetch(self, upload_id: UploadId, wait_seconds: float = 0.0) -> UploadedFile:
        """Read a completed slot back as the model-facing upload.

        Async so the in-memory store and a future remote fetch share one shape.

        When the bytes have not arrived yet and *wait_seconds* is positive, wait
        for a :meth:`put` to complete them. *wait_seconds* bounds the time with
        nothing happening, not the whole wait: each part of the bytes that
        arrives (:meth:`note_progress`) starts it again, so a file that keeps
        arriving is waited for until it is complete, and one that stops for
        *wait_seconds* fails. The wait has no overall limit: a transfer that
        keeps delivering, however slowly, holds the fetch until it completes
        or :meth:`clear` ends the session. The time before the first byte
        arrives is bounded by *wait_seconds* alone. The wait is keyed by
        *upload_id* alone, so it also covers a slot that has not even been
        reserved yet: the reference can arrive before either the reservation or
        the bytes.

        Args:
            upload_id: The slot's id.
            wait_seconds: Seconds without progress to wait for the bytes when
                they are not yet present; ``0`` (the default) fails immediately,
                preserving the resolve-now behaviour for callers that do not
                want to block.

        Returns:
            The upload's name, mime type, and bytes — without the upload id.

        Raises:
            UnknownUploadError: If no slot's bytes exist for *upload_id* and none
                of them arrive for *wait_seconds*, or the store is cleared while
                the fetch waits.
        """
        slot = self._slots.get(upload_id)
        if slot is not None and slot.data is not None:
            return UploadedFile(name=slot.name, mime_type=slot.mime_type, data=slot.data)
        if not wait_seconds > 0:
            raise UnknownUploadError(upload_id)
        epoch = self._epoch
        loop = asyncio.get_running_loop()
        started = loop.time()
        while True:
            last = max(started, self._progress_at.get(upload_id, started))
            remaining = last + wait_seconds - loop.time()
            if remaining <= 0:
                raise UnknownUploadError(upload_id)
            # The bytes, or a part of them, can arrive in the same loop step the
            # wait times out, so a timeout only leads to a re-check of the slot
            # and the idle time.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._activity_event(upload_id).wait(), remaining)
            if self._epoch != epoch:
                raise UnknownUploadError(upload_id)
            slot = self._slots.get(upload_id)
            if slot is not None and slot.data is not None:
                return UploadedFile(name=slot.name, mime_type=slot.mime_type, data=slot.data)

    def clear(self) -> None:
        """Drop every slot, releasing the session's uploaded bytes.

        Wake any fetch still waiting on an unfilled id so it raises promptly
        instead of blocking to its timeout.
        """
        self._slots.clear()
        self._epoch += 1
        self._progress_at.clear()
        activity, self._activity = self._activity, {}
        for event in activity.values():
            event.set()

    def _activity_event(self, upload_id: UploadId) -> asyncio.Event:
        """Return the event the next activity on *upload_id* sets."""
        event = self._activity.get(upload_id)
        if event is None:
            event = asyncio.Event()
            self._activity[upload_id] = event
        return event

    def _signal(self, upload_id: UploadId) -> None:
        """Wake every fetch waiting on *upload_id*; later waits get a new event."""
        event = self._activity.pop(upload_id, None)
        if event is not None:
            event.set()
