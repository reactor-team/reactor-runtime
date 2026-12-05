"""Carry an object across a process boundary as typed values that the reader rebuilds without code.

:func:`encode` writes an object as a tree of typed values: ``None``, ``bool``,
``int``, ``float``, ``str``, ``bytes``, numpy arrays and numpy scalars of the
dtypes in :data:`DTYPES`, ``list``, ``tuple`` and ``dict``, and instances of
dataclasses and enums registered with :func:`payload_type`. Every array goes
into the writer's :class:`~reactor_runtime.ipc.SharedSlot` when there is one,
and inline in the frame when there is none. :func:`decode` rebuilds the tree.
It creates only the types above and runs none of their code: no
``__init__``, ``__post_init__``, ``__new__``, ``__setattr__``, descriptor,
enum hook or ``__hash__``. It checks every length, every array's shape against
its bytes, every span against the block, the nesting depth, and that the
arrays of one frame copy no more bytes out of the block than the block holds.
A frame from a hostile writer is refused with :class:`TypedFrameError`.
:mod:`pickle` imports any class a frame names and calls what the frame tells
it to: that is the difference.

What travels, compared with :func:`~reactor_runtime.ipc.pack`:

* A dataclass or an enum crosses only when both processes registered it. An
  enum member travels as its name. A dataclass travels as its fields, in
  declaration order; an attribute set outside its fields does not travel.
* A ``dict`` key is ``None``, a ``bool``, ``int``, ``float``, ``str`` or
  ``bytes``, or a ``tuple`` of those.
* A ``bytearray`` arrives as ``bytes``. A non-contiguous or non-native-order
  array arrives as a C-contiguous, native-order copy with the same values.
* A torch tensor, an object or structured array, a ``set``, a subclass of a
  builtin, and any other class are refused at :func:`encode`
  with a ``TypeError`` that names the type. Pass ``np.asarray(tensor.cpu())``
  for a tensor.

A frame starts with :data:`MAGIC`, so a reader tells it apart from a pickle.

An array travels inline, as a span of the writer's block that the reader
copies, or, on a link in ``typed-lease`` mode, as a leased span: the reader
maps it read-only and releases its hold id when the array is gone. A reader
refuses a leased span unless its link agreed on ``typed-lease`` when it
opened.
"""

from __future__ import annotations

import dataclasses
import enum
import inspect
import math
import struct
import types
from collections.abc import Callable
from typing import Any, cast, overload

import numpy as np

from reactor_runtime.ipc.slot import SharedSlot, SharedSlotLimitExceeded, SlotReader

MAGIC = b"RTW\x01"
"""The first four bytes of every typed frame."""

DTYPES = (
    "bool",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float16",
    "float32",
    "float64",
    "complex64",
    "complex128",
)
"""The dtypes a frame carries; a frame names one by its index, so the list only grows."""

MAX_DEPTH = 32
"""The deepest a value nests: a record, list, tuple or dict inside another counts one level."""

MAX_NDIM = 32
"""The most dimensions an array has."""

_NONE, _FALSE, _TRUE, _INT, _BIGINT, _FLOAT, _STR, _BYTES = range(8)
_ARRAY, _SCALAR, _RECORD, _LIST, _TUPLE, _DICT, _ENUM = range(8, 15)
_INLINE, _IN_BLOCK, _LEASED = 0, 1, 2

_U8 = struct.Struct("<B")
_U16 = struct.Struct("<H")
_U32 = struct.Struct("<I")
_I64 = struct.Struct("<q")
_F64 = struct.Struct("<d")
_ARRAY_HEAD = struct.Struct("<BBBQQ")  # dtype, ndim, where, offset, nbytes
_U64 = struct.Struct("<Q")  # a leased array's hold id, after its shape
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1

_DTYPE_CODE = {name: code for code, name in enumerate(DTYPES)}
_NP_DTYPES = tuple(np.dtype(name) for name in DTYPES)


class TypedFrameError(ValueError):
    """A frame that is not well-formed, or that names a type this process did not register."""


@dataclasses.dataclass(frozen=True)
class _Record:
    cls: type
    wire_name: bytes
    fields: tuple[str, ...]
    is_enum: bool


_BY_CLASS: dict[type, _Record] = {}
_BY_NAME: dict[str, _Record] = {}


@overload
def payload_type[T: type](cls: T, /) -> T: ...
@overload
def payload_type[T: type](*, name: str) -> Callable[[T], T]: ...
def payload_type(cls: Any = None, /, *, name: str | None = None) -> Any:
    """Register a dataclass or an enum as a type that may cross between processes in a typed frame.

    Decorate each dataclass and enum a request, a result or a signal holds,
    nested ones included, in a module both processes import::

        @payload_type
        @dataclass(frozen=True)
        class Tick:
            tick: int
            latent: np.ndarray

    A typed frame names the class by ``module.qualname``, or by *name* when
    given, and the reader builds only classes registered under the name the
    frame carries. Registering a class again under its name replaces the
    earlier one, as a reloaded module does.

    Args:
        cls: The dataclass.
        name: The name a frame carries for it, in place of ``module.qualname``.

    A class has one name: registering it again under another name drops the
    first.

    Returns:
        The class itself.

    Raises:
        TypeError: *cls* is neither a dataclass nor an enum, or one of its
            fields is a data descriptor, such as a property with a setter,
            which the reader would have to call.
    """

    def register(target: Any) -> Any:
        is_enum = isinstance(target, type) and issubclass(target, enum.Enum)
        if not (is_enum or (isinstance(target, type) and dataclasses.is_dataclass(target))):
            raise TypeError(f"payload_type takes a dataclass or an enum, not {target!r}")
        fields = () if is_enum else tuple(field.name for field in dataclasses.fields(target))
        for field in fields:
            attribute = inspect.getattr_static(target, field, None)
            if hasattr(type(attribute), "__set__") and not isinstance(
                attribute, types.MemberDescriptorType
            ):
                raise TypeError(
                    f"{target.__qualname__}.{field} is a data descriptor: a typed frame sets "
                    "a field directly and calls no code, so make it a plain field"
                )
        wire = name or f"{target.__module__}.{target.__qualname__}"
        record = _Record(target, wire.encode(), fields, is_enum)
        for stale in (_BY_NAME.get(wire), _BY_CLASS.get(target)):
            if stale is not None:
                _BY_CLASS.pop(stale.cls, None)
                _BY_NAME.pop(stale.wire_name.decode(), None)
        _BY_NAME[wire] = record
        _BY_CLASS[target] = record
        return target

    return register if cls is None else register(cls)


def is_typed_frame(data: bytes) -> bool:
    """Whether *data* starts as a typed frame does."""
    return data[: len(MAGIC)] == MAGIC


def encode(obj: Any, slot: SharedSlot | None) -> bytes:
    """Return the typed frame for *obj*, its arrays written into *slot*, or inline with no slot.

    Raises:
        TypeError: *obj* holds a value this codec does not carry, or a
            dataclass no :func:`payload_type` registered. It names the type;
            nothing is written that a reader could see.
        SharedSlotLimitExceeded: The arrays hold more than the slot's
            ``max_bytes``. It names their total size.
        SharedSlotAllocationFailed: The slot had to grow and could not.
    """
    writer = _Writer(slot)
    if slot is not None:
        slot.begin()
    writer.put(obj, 0)
    if writer.refused is not None:
        raise SharedSlotLimitExceeded(writer.needed, writer.refused.limit)
    block = slot.name.encode() if slot is not None and writer.in_block else b""
    return b"".join((MAGIC, _U16.pack(len(block)), block, writer.out))


def decode(data: bytes, reader: SlotReader | None) -> Any:
    """Rebuild the object a typed frame holds; its arrays are copies the caller owns.

    Leased arrays are the exception: a lease-mode link decodes through its own
    reader, which builds them read-only over the writer's block.

    Raises:
        TypedFrameError: *data* is not a well-formed typed frame, names a type
            this process did not register, or holds an array whose shape does
            not match its bytes.
        ValueError: An array's span ends past the block (from the reader).
        OSError: The block the frame names cannot be attached.
    """
    view = memoryview(data)
    if not is_typed_frame(data):
        raise TypedFrameError("not a typed frame")
    try:
        (length,) = _U16.unpack_from(view, len(MAGIC))
        at = len(MAGIC) + _U16.size
        block = _utf8(view, at, length)
        value, at = _Reader(view, block, reader).get(at + length, 0)
    except (struct.error, IndexError) as exc:
        raise TypedFrameError(f"a typed frame ends early: {exc}") from None
    if at != len(view):
        raise TypedFrameError(f"a typed frame has {len(view) - at} bytes after its value")
    return value


class Leasing:
    """A frame whose arrays go into leased spans of the writer's block: :func:`prepare` builds it.

    The frame is complete except for where each array lives. The writer
    reserves one span per entry of :attr:`lengths`, then :meth:`finish` copies
    each array into its span and returns the frame.
    """

    def __init__(self, writer: _Writer) -> None:
        self._out = writer.out
        self._leased = writer.leased

    @property
    def lengths(self) -> list[int]:
        """The bytes of each array, in the order :meth:`finish` takes their spans."""
        return [array.nbytes for _, array in self._leased]

    def size(self, block: str) -> int:
        """The frame's length once finished in the block named *block*."""
        name = block.encode() if self._leased else b""
        return len(MAGIC) + _U16.size + len(name) + len(self._out)

    def finish(self, block: str, buf: memoryview, spans: list[tuple[int, int]]) -> bytes:
        """Copy each array into its span of *buf*, the block named *block*; return the frame.

        Args:
            block: The block's name, which the frame carries.
            buf: The block's writable bytes.
            spans: ``(hold id, offset)`` for each array, in :attr:`lengths` order.
        """
        if len(spans) != len(self._leased):
            raise ValueError(f"{len(self._leased)} arrays need as many spans, not {len(spans)}")
        out = bytearray(self._out)
        for (head, array), (hold, offset) in zip(self._leased, spans, strict=True):
            buf[offset : offset + array.nbytes] = array.reshape(-1).view(np.uint8).data
            _U64.pack_into(out, head + 3, offset)
            ndim = out[head + 1]
            _U64.pack_into(out, head + _ARRAY_HEAD.size + 8 * ndim, hold)
        name = block.encode() if self._leased else b""
        return b"".join((MAGIC, _U16.pack(len(name)), name, out))


def prepare(obj: Any) -> Leasing:
    """Encode *obj* for a ``typed-lease`` link: each non-empty array goes into a leased span.

    Nothing is written into a block yet: the caller reserves the spans, then
    calls :meth:`Leasing.finish`.

    Raises:
        TypeError: *obj* holds a value this codec does not carry, as for :func:`encode`.
    """
    writer = _Writer(None, lease=True)
    writer.put(obj, 0)
    return Leasing(writer)


class _Writer:
    def __init__(self, slot: SharedSlot | None, *, lease: bool = False) -> None:
        self.slot = slot
        self.lease = lease
        self.leased: list[tuple[int, np.ndarray]] = []
        self.out = bytearray()
        self.in_block = False
        self.needed = 0
        self.refused: SharedSlotLimitExceeded | None = None

    def put(self, obj: Any, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise TypeError(f"a value nests deeper than {MAX_DEPTH} levels")
        out = self.out
        kind = type(obj)
        if obj is None:
            out.append(_NONE)
        elif kind is bool:
            out.append(_TRUE if obj else _FALSE)
        elif kind is int:
            if _I64_MIN <= obj <= _I64_MAX:
                out.append(_INT)
                out += _I64.pack(obj)
            else:
                raw = obj.to_bytes((obj.bit_length() + 8) // 8, "little", signed=True)
                out.append(_BIGINT)
                out += _U32.pack(len(raw))
                out += raw
        elif kind is float:
            out.append(_FLOAT)
            out += _F64.pack(obj)
        elif kind is str:
            raw = obj.encode()
            out.append(_STR)
            out += _U32.pack(len(raw))
            out += raw
        elif kind is bytes or kind is bytearray:
            out.append(_BYTES)
            out += _U32.pack(len(obj))
            out += obj
        elif kind is np.ndarray:
            self._array(obj)
        elif isinstance(obj, np.generic):
            code = self._dtype(obj.dtype, kind.__name__)
            out.append(_SCALAR)
            out.append(code)
            out += np.asarray(obj, dtype=_NP_DTYPES[code]).tobytes()
        elif kind is list or kind is tuple:
            out.append(_LIST if kind is list else _TUPLE)
            out += _U32.pack(len(obj))
            for item in obj:
                self.put(item, depth + 1)
        elif kind is dict:
            out.append(_DICT)
            out += _U32.pack(len(obj))
            for key, item in obj.items():
                if not _plain_key(key):
                    raise TypeError(
                        f"a typed frame cannot carry a dict key of type {type(key).__name__}: "
                        "a key is None, bool, int, float, str, bytes or a tuple of those"
                    )
                self.put(key, depth + 1)
                self.put(item, depth + 1)
        else:
            record = _BY_CLASS.get(kind)
            if record is None:
                raise TypeError(_cannot_carry(kind))
            if record.is_enum and obj.name not in cast("type[enum.Enum]", kind).__members__:
                raise TypeError(
                    f"a typed frame cannot carry {kind.__qualname__} value {obj.value!r}: it "
                    "carries a named member, so send a combined flag as its int value"
                )
            out.append(_ENUM if record.is_enum else _RECORD)
            out += _U16.pack(len(record.wire_name))
            out += record.wire_name
            if record.is_enum:
                self.put(obj.name, depth + 1)
                return
            out += _U16.pack(len(record.fields))
            for field in record.fields:
                self.put(getattr(obj, field), depth + 1)

    def _dtype(self, dtype: np.dtype, what: str) -> int:
        code = _DTYPE_CODE.get(dtype.name) if dtype.fields is None else None
        if code is None:
            raise TypeError(
                f"a typed frame cannot carry {what} of dtype {dtype}: it carries "
                f"{', '.join(DTYPES)}"
            )
        return code

    def _array(self, array: np.ndarray) -> None:
        code = self._dtype(array.dtype, "an array")
        if array.ndim > MAX_NDIM:
            raise TypeError(
                f"a typed frame cannot carry an array of more than {MAX_NDIM} dimensions"
            )
        if not array.dtype.isnative:
            array = array.astype(array.dtype.newbyteorder("="))
        if not array.flags.c_contiguous:
            array = array.copy(order="C")
        offset = 0
        where = _INLINE
        if self.lease and array.nbytes:
            where = _LEASED
        elif self.slot is not None and array.nbytes:
            where = _IN_BLOCK
            self.in_block = True
            self.needed += array.nbytes
            if self.refused is None:
                try:
                    offset, _ = self.slot.write(array.reshape(-1).view(np.uint8))
                except SharedSlotLimitExceeded as exc:
                    self.refused = exc
        out = self.out
        out.append(_ARRAY)
        head = len(out)
        out += _ARRAY_HEAD.pack(code, array.ndim, where, offset, array.nbytes)
        out += struct.pack(f"<{array.ndim}Q", *array.shape)
        if where == _LEASED:
            self.leased.append((head, array))
            out += _U64.pack(0)
        if where == _INLINE:
            out += array.reshape(-1).view(np.uint8).data


class _Reader:
    def __init__(self, view: memoryview, block: str, reader: SlotReader | None) -> None:
        self.view = view
        self.block = block
        self.reader = reader
        self.attached = False
        self.copied = 0

    def get(self, at: int, depth: int) -> tuple[Any, int]:
        if depth > MAX_DEPTH:
            raise TypedFrameError(f"a value nests deeper than {MAX_DEPTH} levels")
        view = self.view
        tag = view[at]
        at += 1
        if tag == _NONE:
            return None, at
        if tag in (_FALSE, _TRUE):
            return tag == _TRUE, at
        if tag == _INT:
            return _I64.unpack_from(view, at)[0], at + _I64.size
        if tag == _BIGINT:
            n, at = self._length(at, 1)
            return int.from_bytes(view[at : at + n], "little", signed=True), at + n
        if tag == _FLOAT:
            return _F64.unpack_from(view, at)[0], at + _F64.size
        if tag == _STR:
            n, at = self._length(at, 1)
            return _utf8(view, at, n), at + n
        if tag == _BYTES:
            n, at = self._length(at, 1)
            return bytes(view[at : at + n]), at + n
        if tag == _ARRAY:
            return self._array(at)
        if tag == _SCALAR:
            dtype = self._dtype(view[at])
            at += 1
            end = at + dtype.itemsize
            if end > len(view):
                raise TypedFrameError("a scalar ends past the frame")
            return np.frombuffer(view[at:end], dtype=dtype)[0], end
        if tag in (_LIST, _TUPLE):
            n, at = self._length(at, 1)
            items = []
            for _ in range(n):
                item, at = self.get(at, depth + 1)
                items.append(item)
            return (items if tag == _LIST else tuple(items)), at
        if tag == _DICT:
            n, at = self._length(at, 2)
            mapping: dict[Any, Any] = {}
            for _ in range(n):
                key, at = self.get(at, depth + 1)
                if not _plain_key(key):
                    raise TypedFrameError(
                        f"a dict key of type {type(key).__name__} is not a plain value"
                    )
                item, at = self.get(at, depth + 1)
                mapping[key] = item
            return mapping, at
        if tag in (_RECORD, _ENUM):
            return self._record(at, depth, is_enum=tag == _ENUM)
        raise TypedFrameError(f"unknown value tag {tag}")

    def _length(self, at: int, least: int) -> tuple[int, int]:
        """Read a count of items of at least *least* bytes each; check that the frame holds them."""
        (n,) = _U32.unpack_from(self.view, at)
        at += _U32.size
        if at + n * least > len(self.view):
            raise TypedFrameError(f"a length of {n} passes the frame")
        return n, at

    def _dtype(self, code: int) -> np.dtype:
        if code >= len(_NP_DTYPES):
            raise TypedFrameError(
                f"dtype code {code} is not one of the {len(DTYPES)} this codec knows"
            )
        return _NP_DTYPES[code]

    def _array(self, at: int) -> tuple[np.ndarray, int]:
        code, ndim, where, offset, nbytes = _ARRAY_HEAD.unpack_from(self.view, at)
        at += _ARRAY_HEAD.size
        dtype = self._dtype(code)
        if ndim > MAX_NDIM:
            raise TypedFrameError(f"an array of {ndim} dimensions passes the {MAX_NDIM} limit")
        shape = struct.unpack_from(f"<{ndim}Q", self.view, at)
        at += 8 * ndim
        if math.prod(shape) * dtype.itemsize != nbytes:
            raise TypedFrameError(
                f"an array's shape {list(shape)} of {dtype} does not hold its {nbytes} bytes"
            )
        if nbytes == 0:
            return np.empty(shape, dtype=dtype), at
        if where == _INLINE:
            if at + nbytes > len(self.view):
                raise TypedFrameError("an inline array ends past the frame")
            raw = bytearray(self.view[at : at + nbytes])
            at += nbytes
        elif where == _IN_BLOCK:
            raw = self._copy(offset, nbytes)
        elif where == _LEASED:
            (hold,) = _U64.unpack_from(self.view, at)
            return self._lease(offset, nbytes, dtype, shape, hold), at + _U64.size
        else:
            raise TypedFrameError(f"an array names an unknown place {where}")
        return np.frombuffer(raw, dtype=dtype).reshape(shape), at

    def _lease(
        self, offset: int, nbytes: int, dtype: np.dtype, shape: tuple[int, ...], hold: int
    ) -> np.ndarray:
        lease = getattr(self.reader, "lease", None)
        if lease is None or not self.block:
            raise TypedFrameError(
                "a leased array on a link that did not agree on typed-lease, or with no block"
            )
        assert self.reader is not None
        if not self.attached:
            self.reader.attach(self.block)
            self.attached = True
        return lease(offset, nbytes, dtype, shape, hold)

    def _copy(self, offset: int, nbytes: int) -> bytearray:
        if self.reader is None or not self.block:
            raise TypedFrameError(
                "an array is in a block, and the frame names none to read it from"
            )
        if not self.attached:
            self.reader.attach(self.block)
            self.attached = True
        self.copied += nbytes
        if self.copied > self.reader.size:
            raise TypedFrameError(
                f"a frame's arrays copy {self.copied} bytes out of a block of {self.reader.size}"
            )
        return self.reader.copy(offset, nbytes)

    def _record(self, at: int, depth: int, *, is_enum: bool) -> tuple[Any, int]:
        (length,) = _U16.unpack_from(self.view, at)
        at += _U16.size
        name = _utf8(self.view, at, length)
        at += length
        record = _BY_NAME.get(name)
        if record is None:
            raise TypedFrameError(
                f"a frame holds a {name}, which this process did not register with "
                "@payload_type: import its module before the link carries it"
            )
        if record.is_enum != is_enum:
            raise TypedFrameError(f"a frame holds a {name} as the wrong kind of value")
        if is_enum:
            member, at = self.get(at, depth + 1)
            members = cast("type[enum.Enum]", record.cls).__members__
            if type(member) is not str or member not in members:
                raise TypedFrameError(f"a frame holds a {name} that names none of its members")
            return members[member], at
        (count,) = _U16.unpack_from(self.view, at)
        at += _U16.size
        if count != len(record.fields):
            raise TypedFrameError(
                f"a frame holds a {name} of {count} fields, and this process's has "
                f"{len(record.fields)}: run both processes from the same code"
            )
        obj = object.__new__(record.cls)
        for field in record.fields:
            value, at = self.get(at, depth + 1)
            object.__setattr__(obj, field, value)
        return obj, at


def _plain_key(key: Any, depth: int = 0) -> bool:
    """Whether *key* hashes without running code a frame could choose."""
    kind = type(key)
    if kind is tuple:
        return depth < MAX_DEPTH and all(_plain_key(item, depth + 1) for item in key)
    return any(kind is plain for plain in (type(None), bool, int, float, str, bytes))


def _utf8(view: memoryview, at: int, n: int) -> str:
    if at + n > len(view):
        raise TypedFrameError("a string ends past the frame")
    try:
        return bytes(view[at : at + n]).decode()
    except UnicodeDecodeError as exc:
        raise TypedFrameError(f"a string is not UTF-8: {exc}") from None


def _cannot_carry(kind: type) -> str:
    name = f"{kind.__module__}.{kind.__qualname__}"
    if dataclasses.is_dataclass(kind) or issubclass(kind, enum.Enum):
        return (
            f"a typed frame cannot carry {name}: decorate it with @payload_type "
            "(reactor_runtime.ipc.payload_type) in a module both processes import"
        )
    if kind.__module__.split(".")[0] == "torch":
        return f"a typed frame cannot carry {name}: pass np.asarray(tensor.cpu())"
    return (
        f"a typed frame cannot carry {name}: it carries None, bool, int, float, str, bytes, "
        "numpy arrays and scalars, list, tuple, dict and @payload_type dataclasses"
    )
