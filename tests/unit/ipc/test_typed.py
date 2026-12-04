"""A typed frame carries real payloads intact, and a hostile frame is refused and runs no code."""

from __future__ import annotations

import contextlib
import enum
import pickle
import random
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from reactor_runtime.ipc import (
    SharedSlot,
    SharedSlotLimitExceeded,
    SlotReader,
    TypedFrameError,
    payload_type,
    typed,
)


@payload_type
class Mode(enum.Enum):
    FAST = "fast"
    SLOW = "slow"


@payload_type(name="tests.One")
@dataclass(frozen=True)
class One:
    value: int


@payload_type
@dataclass(frozen=True)
class AudioIn:
    audio: np.ndarray
    silent: bool
    avatar: bytes | None
    avatar_id: int
    frames: int = 8


@payload_type
@dataclass(frozen=True)
class Request:
    """The shapes production payloads use: nested records, tuples, optional arrays and enums."""

    input: AudioIn
    seq: int
    seed: int = 42
    portrait: np.ndarray | None = None
    schedule: tuple[float, ...] | None = None
    mode: Mode = Mode.FAST


@payload_type
@dataclass
class Output:
    """A mutable record with a list, a dict of numbers and a dict of lists of arrays."""

    commands: list
    compute_ms: float
    stats: dict = field(default_factory=dict)
    images: dict[str, list[np.ndarray]] = field(default_factory=dict)


@dataclass(frozen=True)
class Unregistered:
    value: int


@pytest.fixture
def ends(tmp_path: Path) -> Iterator[tuple[SharedSlot, SlotReader]]:
    slot = SharedSlot(prefix="tt_", initial_bytes=1 << 20, max_bytes=1 << 20, directory=tmp_path)
    reader = SlotReader(directory=tmp_path)
    yield slot, reader
    reader.close()
    slot.close()


def _request() -> Request:
    rng = np.random.default_rng(0)
    return Request(
        input=AudioIn(
            audio=rng.standard_normal(1280).astype(np.float32),
            silent=False,
            avatar=b"\x00\x01png",
            avatar_id=3,
        ),
        seq=7,
        seed=2**70,
        portrait=rng.integers(0, 255, (64, 48, 3), dtype=np.uint8),
        schedule=(0.5, 1.25),
        mode=Mode.SLOW,
    )


def _output() -> Output:
    return Output(
        commands=[[0.1, 0.2], [0.3, 0.4]],
        compute_ms=12.5,
        stats={"queue": np.float32(1.5), "count": np.int64(3), "ok": np.bool_(True), 5: None},
        images={"wrist": [np.zeros((2, 2), np.float16), np.ones((0, 3), np.int32)]},
    )


def _assert_same(got: Any, want: Any) -> None:
    assert type(got) is type(want)
    if isinstance(want, np.ndarray):
        assert isinstance(got, np.ndarray)
        assert got.dtype == want.dtype
        np.testing.assert_array_equal(got, want)
    elif isinstance(want, list | tuple):
        assert isinstance(got, list | tuple)
        assert len(got) == len(want)
        for g, w in zip(got, want, strict=True):
            _assert_same(g, w)
    elif isinstance(want, dict):
        assert isinstance(got, dict)
        assert list(got) == list(want)
        for key, item in want.items():
            _assert_same(got[key], item)
    elif hasattr(want, "__dataclass_fields__"):
        for name in want.__dataclass_fields__:
            _assert_same(getattr(got, name), getattr(want, name))
    else:
        assert got == want


@pytest.mark.parametrize("make", [_request, _output])
@pytest.mark.parametrize("in_block", [True, False])
def test_a_payload_arrives_with_its_types_and_values(
    ends: tuple[SharedSlot, SlotReader], make: object, in_block: bool
) -> None:
    slot, reader = ends
    payload = make()  # ty: ignore[call-non-callable]
    frame = typed.encode(payload, slot if in_block else None)
    _assert_same(typed.decode(frame, reader), payload)


def test_arrays_travel_in_the_block_and_arrive_as_writable_copies(
    ends: tuple[SharedSlot, SlotReader],
) -> None:
    slot, reader = ends
    latent = np.ones((16, 90, 160), np.float16)
    frame = typed.encode({"latent": latent}, slot)
    assert len(frame) < 200  # the bytes stayed in the block
    got = typed.decode(frame, reader)["latent"]
    slot.begin()
    slot.write(np.zeros(latent.nbytes, np.uint8))  # the writer reuses its block at once
    np.testing.assert_array_equal(got, latent)
    got[0, 0, 0] = 2  # its own copy


def test_an_inline_array_arrives_writable() -> None:
    got = typed.decode(typed.encode(np.arange(4), None), None)
    got[0] = 9


@pytest.mark.parametrize(
    "array",
    [
        np.arange(24, dtype=np.float32).reshape(4, 6)[:, ::2],  # not contiguous
        np.arange(6, dtype=">i4"),  # big-endian
        np.asfortranarray(np.arange(6, dtype=np.int16).reshape(2, 3)),
        np.array(3.5, dtype=np.float64),  # zero dimensions
        np.zeros((0, 4), np.uint8),
        np.array([1 + 2j], np.complex64),
    ],
)
def test_an_array_arrives_with_its_values_in_native_c_order(
    ends: tuple[SharedSlot, SlotReader], array: np.ndarray
) -> None:
    slot, reader = ends
    got = typed.decode(typed.encode(array, slot), reader)
    assert got.dtype.isnative
    assert got.flags.c_contiguous
    assert got.shape == array.shape
    np.testing.assert_array_equal(got, array)


def test_a_bytearray_arrives_as_bytes() -> None:
    assert typed.decode(typed.encode(bytearray(b"ab"), None), None) == b"ab"


def test_a_record_is_built_without_running_its_init() -> None:
    calls: list[int] = []

    @payload_type(name="tests.Counted")
    @dataclass(frozen=True)
    class Counted:
        value: int

        def __post_init__(self) -> None:
            calls.append(self.value)

    frame = typed.encode(Counted(1), None)
    calls.clear()
    got = typed.decode(frame, None)
    assert calls == []
    assert type(got) is Counted
    assert got.value == 1


@pytest.mark.parametrize(
    ("value", "names"),
    [
        (Unregistered(1), ["Unregistered", "@payload_type"]),
        ({1, 2}, ["builtins.set"]),
        (np.array([object()]), ["dtype object"]),
        (np.zeros(2, dtype=[("a", "i4")]), ["dtype"]),
        (np.datetime64("2026-01-01"), ["datetime64"]),
        (enum.Enum("Loose", "A").A, ["Loose", "@payload_type"]),
    ],
)
def test_a_value_the_codec_does_not_carry_is_refused_by_name(
    value: object, names: list[str]
) -> None:
    with pytest.raises(TypeError) as raised:
        typed.encode({"x": [value]}, None)
    for name in names:
        assert name in str(raised.value)


def test_a_torch_tensor_is_refused_with_the_fix() -> None:
    tensor_type = type("Tensor", (), {"__module__": "torch"})
    with pytest.raises(TypeError, match=r"np\.asarray\(tensor\.cpu\(\)\)"):
        typed.encode(tensor_type(), None)


def test_arrays_past_the_block_are_refused_naming_their_total(tmp_path: Path) -> None:
    slot = SharedSlot(prefix="tl_", initial_bytes=4096, max_bytes=4096, directory=tmp_path)
    try:
        with pytest.raises(SharedSlotLimitExceeded) as raised:
            typed.encode([np.zeros(3000, np.uint8), np.zeros(3000, np.uint8)], slot)
        assert raised.value.needed == 6000
    finally:
        slot.close()


def test_payload_type_takes_only_dataclasses_and_enums() -> None:
    with pytest.raises(TypeError, match="dataclass or an enum"):
        payload_type(int)


def test_registering_a_name_again_replaces_the_class() -> None:
    @payload_type(name="tests.Reloaded")
    @dataclass(frozen=True)
    class First:
        value: int

    @payload_type(name="tests.Reloaded")
    @dataclass(frozen=True)
    class Second:
        value: int

    assert type(typed.decode(typed.encode(Second(1), None), None)) is Second
    with pytest.raises(TypeError, match="@payload_type"):
        typed.encode(First(1), None)


# -- hostile frames ----------------------------------------------------------------------


class _Marker:
    """Pickled, it creates a file when it is unpickled."""

    def __init__(self, path: str) -> None:
        self.path = path

    def __reduce__(self) -> tuple[object, tuple[str, str]]:
        return (open, (self.path, "w"))


def _frame(value: bytes, block: bytes = b"") -> bytes:
    return typed.MAGIC + struct.pack("<H", len(block)) + block + value


def _record(name: bytes, count: int) -> bytes:
    return bytes([10]) + struct.pack("<H", len(name)) + name + struct.pack("<H", count)


def _array_head(code: int, shape: tuple[int, ...], where: int, offset: int, nbytes: int) -> bytes:
    head = bytes([8]) + struct.pack("<BBBQQ", code, len(shape), where, offset, nbytes)
    return head + struct.pack(f"<{len(shape)}Q", *shape)


def test_a_pickle_is_refused_without_running_it(tmp_path: Path) -> None:
    marker = tmp_path / "marker"
    with pytest.raises(TypedFrameError, match="not a typed frame"):
        typed.decode(pickle.dumps(_Marker(str(marker))), None)
    assert not marker.exists()


def test_a_frame_that_embeds_a_pickle_as_bytes_gets_bytes(tmp_path: Path) -> None:
    marker = tmp_path / "marker"
    payload = pickle.dumps(_Marker(str(marker)))
    assert typed.decode(typed.encode(payload, None), None) == payload
    assert not marker.exists()


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (_frame(_record(b"os.system", 1) + bytes([6]) + b"\x02\x00\x00\x00ls"), "did not register"),
        (_frame(_record(b"tests.One", 2) + (bytes([3]) + bytes(8)) * 2), "2 fields"),
        (_frame(_array_head(9, (4,), 0, 0, 1 << 30)), "does not hold"),
        (_frame(_array_head(10, (1 << 20,), 0, 0, 4 << 20)), "ends past the frame"),
        (_frame(_array_head(99, (1,), 0, 0, 1)), "dtype code 99"),
        (_frame(_array_head(1, (1,), 7, 0, 1)), "unknown place"),
        (_frame(_array_head(1, (8,), 1, 0, 8)), "names none"),
        (_frame(bytes([11]) + struct.pack("<I", 1 << 30)), "passes the frame"),
        (_frame(bytes([0x7F])), "unknown value tag"),
        (_frame(bytes([0, 0])), "after its value"),
        (_frame(bytes([3, 1, 2])), "ends early"),
        (_frame(bytes([6]) + struct.pack("<I", 2) + b"\xff\xfe"), "not UTF-8"),
        (_frame((bytes([11]) + struct.pack("<I", 1)) * 40 + bytes([0])), "deeper"),
        (
            _frame(bytes([13]) + struct.pack("<I", 1) + bytes([11]) + bytes(4) + bytes([0])),
            "not a plain value",
        ),
        (
            _frame(bytes([14]) + struct.pack("<H", 9) + b"tests.Two" + bytes([0])),
            "did not register",
        ),
    ],
)
def test_a_malformed_frame_is_refused_naming_the_fault(frame: bytes, message: str) -> None:
    with pytest.raises(TypedFrameError, match=message):
        typed.decode(frame, None)


def test_a_span_past_the_block_is_refused_by_the_reader(
    ends: tuple[SharedSlot, SlotReader],
) -> None:
    slot, reader = ends
    typed.encode(np.zeros(8, np.uint8), slot)  # the block exists
    frame = _frame(_array_head(1, (16,), 1, (1 << 20) - 8, 16), slot.name.encode())
    with pytest.raises(ValueError, match="past the block"):
        typed.decode(frame, reader)


def test_a_record_registered_as_a_dataclass_is_not_read_as_an_enum() -> None:
    value = bytes([0])
    frame = _frame(bytes([14]) + struct.pack("<H", 9) + b"tests.One" + value)
    with pytest.raises(TypedFrameError, match="wrong kind"):
        typed.decode(frame, None)


def test_an_enum_value_that_is_not_a_member_is_refused() -> None:
    name = f"{Mode.__module__}.{Mode.__qualname__}".encode()
    frame = _frame(
        bytes([14]) + struct.pack("<H", len(name)) + name + bytes([6]) + struct.pack("<I", 1) + b"x"
    )
    with pytest.raises(TypedFrameError, match="names none of its members"):
        typed.decode(frame, None)


@pytest.mark.parametrize("seed", range(4))
def test_any_cut_or_changed_frame_is_read_or_refused_and_nothing_else_escapes(
    ends: tuple[SharedSlot, SlotReader], seed: int
) -> None:
    """Every prefix of a real frame, and the frame with random bytes changed, decodes or raises
    ``TypedFrameError``, or the reader's ``ValueError`` or ``OSError`` for a span or a block."""
    slot, reader = ends
    frame = typed.encode(_request() if seed % 2 else _output(), slot)
    rng = random.Random(seed)
    candidates = [frame[:cut] for cut in range(len(frame))]
    for _ in range(1500):
        changed = bytearray(frame)
        for _ in range(rng.randint(1, 4)):
            changed[rng.randrange(len(typed.MAGIC), len(changed))] = rng.randrange(256)
        candidates.append(bytes(changed))
    for candidate in candidates:
        with contextlib.suppress(TypedFrameError, ValueError, OSError):
            typed.decode(candidate, reader)


def test_a_frame_that_names_one_span_many_times_is_refused(
    ends: tuple[SharedSlot, SlotReader],
) -> None:
    slot, reader = ends
    typed.encode(np.zeros(8, np.uint8), slot)  # the block exists
    span = _array_head(2, (1 << 19,), 1, 0, 1 << 19)
    frame = _frame(bytes([11]) + struct.pack("<I", 3) + span * 3, slot.name.encode())
    with pytest.raises(TypedFrameError, match="copy 1572864 bytes out of a block of 1048576"):
        typed.decode(frame, reader)


def test_an_enum_member_is_read_by_name_and_its_hooks_never_run() -> None:
    @payload_type(name="tests.Hooked")
    class Hooked(enum.Enum):
        A = 1

        @classmethod
        def _missing_(cls, value: object) -> Hooked:
            raise RuntimeError("a hook ran")

    assert typed.decode(typed.encode(Hooked.A, None), None) is Hooked.A
    frame = _frame(
        bytes([14]) + struct.pack("<H", 12) + b"tests.Hooked" + bytes([3]) + struct.pack("<q", 1)
    )
    with pytest.raises(TypedFrameError, match="names none of its members"):
        typed.decode(frame, None)


def test_a_field_that_is_a_data_descriptor_is_refused_at_registration() -> None:
    @dataclass
    class Guarded:
        value: int = 0

    Guarded.value = property(lambda self: 0, lambda self, v: None)  # ty: ignore[invalid-assignment]
    with pytest.raises(TypeError, match=r"Guarded\.value is a data descriptor"):
        payload_type(Guarded)


def test_a_class_registered_under_a_new_name_keeps_only_that_name() -> None:
    @dataclass(frozen=True)
    class Renamed:
        value: int

    @dataclass(frozen=True)
    class Taker:
        value: int

    payload_type(name="tests.first")(Renamed)
    payload_type(name="tests.second")(Renamed)
    payload_type(name="tests.first")(Taker)
    assert type(typed.decode(typed.encode(Renamed(1), None), None)) is Renamed
    assert type(typed.decode(typed.encode(Taker(1), None), None)) is Taker


@pytest.mark.parametrize("key", [One(1), (1, One(2)), frozenset({1})])
def test_a_dict_key_that_is_not_a_plain_value_is_refused(key: object) -> None:
    with pytest.raises(TypeError, match="dict key"):
        typed.encode({key: 1}, None)


def test_a_combined_flag_is_refused_at_encode_naming_the_fix() -> None:
    @payload_type(name="tests.Bits")
    class Bits(enum.Flag):
        A = 1
        B = 2

    assert typed.decode(typed.encode(Bits.B, None), None) is Bits.B
    with pytest.raises(TypeError, match="send a combined flag as its int value"):
        typed.encode(Bits.A | Bits.B, None)


def test_a_deeply_nested_tuple_key_is_refused_without_recursing_away() -> None:
    key: tuple = ()
    for _ in range(600):
        key = (key,)
    with pytest.raises(TypeError, match="dict key"):
        typed.encode({key: 1}, None)


def test_a_bad_enum_member_is_refused_without_rendering_the_value() -> None:
    rendered: list[int] = []

    @payload_type(name="tests.Loud")
    @dataclass(frozen=True)
    class Loud:
        value: int

        def __repr__(self) -> str:
            rendered.append(self.value)
            return "Loud"

    name = f"{Mode.__module__}.{Mode.__qualname__}".encode()
    member = typed.encode(Loud(1), None)[len(typed.MAGIC) + 2 :]
    frame = _frame(bytes([14]) + struct.pack("<H", len(name)) + name + member)
    with pytest.raises(TypedFrameError, match="names none of its members"):
        typed.decode(frame, None)
    assert rendered == []


def test_a_key_whose_type_claims_to_equal_int_is_refused() -> None:
    class LooksLikeInt(type):
        def __eq__(cls, other: object) -> bool:
            return other is int or super().__eq__(other)

        __hash__ = type.__hash__

    class Key(metaclass=LooksLikeInt):
        pass

    with pytest.raises(TypeError, match="dict key"):
        typed.encode({Key(): 1}, None)
