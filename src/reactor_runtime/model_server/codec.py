"""How a link encodes what it sends: pickle, or typed values the reader rebuilds without code.

A link takes one of :data:`~reactor_runtime.model_server.config.CODECS`, the
same on both ends. ``pickle`` encodes with :func:`reactor_runtime.ipc.pack`,
and its reader runs whatever code the frame names. ``typed`` encodes with
:mod:`reactor_runtime.ipc.typed`, and its reader builds only plain values,
numpy arrays and the dataclasses both ends registered with
:func:`~reactor_runtime.model_server.payload_type`. Either way the arrays of
a step or a result travel in the sender's shared block.
"""

from __future__ import annotations

import pickle
from typing import Any

from reactor_runtime.ipc import SharedSlot, SlotReader, pack, typed, unpack
from reactor_runtime.model_server.config import CODEC_ENV, CODECS


def is_typed(codec: str) -> bool:
    """Whether *codec* encodes with :mod:`reactor_runtime.ipc.typed`: ``typed``, ``typed-lease``."""
    return codec != "pickle"


def check_codec(codec: str) -> str:
    """Return *codec* if it is one of :data:`~reactor_runtime.model_server.config.CODECS`.

    Raises:
        ValueError: It is not.
    """
    if codec not in CODECS:
        raise ValueError(f"unknown link codec {codec!r}: use one of {', '.join(CODECS)}")
    return codec


def dumps(codec: str, obj: Any) -> bytes:
    """Encode *obj* whole, its arrays inline.

    Raises:
        TypeError: The typed codec does not carry a value *obj* holds.
        Exception: Whatever pickling raises for an object that does not pickle.
    """
    if is_typed(codec):
        return typed.encode(obj, None)
    return pickle.dumps(obj, protocol=5)


def loads(codec: str, data: bytes) -> Any:
    """Decode what :func:`dumps` encoded.

    Raises:
        Exception: The frame is not one *codec* reads, or names a type it does not build.
    """
    if is_typed(codec):
        return typed.decode(data, None)
    return pickle.loads(data)


def pack_message(codec: str, message: Any, slot: SharedSlot | None) -> bytes:
    """Encode *message*, its arrays written into *slot*, or inline with no slot.

    Raises:
        TypeError: The typed codec does not carry a value *message* holds.
        SharedSlotLimitExceeded: The arrays hold more than the slot's ``max_bytes``.
        SharedSlotAllocationFailed: The slot had to grow and could not.
    """
    if is_typed(codec):
        return typed.encode(message, slot)
    return pack(message, slot)


def unpack_message(codec: str, header: bytes, reader: SlotReader) -> Any:
    """Decode what :func:`pack_message` encoded, its arrays copied out of the block.

    A leased array is not copied: a ``typed-lease`` reader builds it read-only
    over the block (:class:`reactor_runtime.ipc.lease.LeaseReader`).

    Raises:
        TypedFrameError: The typed codec cannot read the frame.
        pickle.UnpicklingError: The pickle codec cannot read the frame.
        OSError: The block the frame names cannot be attached.
        ValueError: An array's span ends past the block.
    """
    if is_typed(codec):
        return typed.decode(header, reader)
    return unpack(header, reader)


def mismatch(codec: str, data: bytes) -> str | None:
    """Say how to fix a frame *codec* cannot read because the peer uses the other codec."""
    if is_typed(codec) and data[:1] == b"\x80":
        other = "pickle"
    elif codec == "pickle" and typed.is_typed_frame(data):
        other = "typed"
    else:
        return None
    return differ(codec, other)


def differ(codec: str, other: str) -> str:
    """Say how to fix a link whose end uses *codec* and whose peer uses *other*."""
    return (
        f"this end encodes the link with {codec} and its peer with {other}: set {CODEC_ENV} "
        "to the same value on the model server and on every session runtime"
    )


def unreadable_hello(codec: str, data: bytes, error: str) -> str:
    """Say how to fix a first frame that *codec* cannot read as a hello.

    The peer may use the other codec (:func:`mismatch`), another value of the
    same setting, or another runtime version, whose hello this end does not
    know.
    """
    return mismatch(codec, data) or (
        f"the model server cannot read the session's hello ({error}): set {CODEC_ENV} "
        "to the same value, and run the same runtime version, on the model server and on "
        "every session runtime"
    )
