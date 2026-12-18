from dataclasses import dataclass
from typing import Any

import pytest

from reactor_runtime.core.fields import (
    NO_DEFAULT,
    FieldInfo,
    InputField,
    check_constraints,
    merge_constraints,
    raise_if_default_invalid,
    raise_if_default_not_static,
    validate_field,
)


def test_input_field_carries_constraints() -> None:
    info = InputField(default=1.0, ge=0.0, le=2.0, description="a level")
    assert isinstance(info, FieldInfo)
    assert info.default == 1.0
    assert info.ge == 0.0
    assert info.le == 2.0
    assert info.description == "a level"


def test_input_field_without_default_is_required() -> None:
    assert InputField().default is NO_DEFAULT


def test_a_field_opts_out_of_moderation_by_default() -> None:
    assert InputField().moderate is False
    assert FieldInfo().moderate is False


def test_a_field_opts_in_to_moderation_explicitly() -> None:
    assert InputField(moderate=True).moderate is True


def test_input_field_rejects_default_factory() -> None:
    with pytest.raises(TypeError, match="default_factory"):
        InputField(default_factory=list)


@pytest.mark.parametrize(
    ("value", "ok"),
    [(1, True), (5, True), (-1, False), (6, False)],
)
def test_validate_field_bounds(value: int, ok: bool) -> None:
    info = InputField(ge=0, le=5)
    passed, _ = validate_field("x", value, info)
    assert passed is ok


def test_validate_field_choices() -> None:
    info = InputField(choices=["a", "b"])
    assert validate_field("x", "a", info)[0] is True
    passed, reason = validate_field("x", "z", info)
    assert passed is False
    assert "choices" in reason


def test_validate_field_length() -> None:
    info = InputField(min_length=2, max_length=4)
    assert validate_field("x", "abc", info)[0] is True
    assert validate_field("x", "a", info)[0] is False
    assert validate_field("x", "abcde", info)[0] is False


def test_validate_field_incomparable_value_is_a_reason_not_a_crash() -> None:
    passed, reason = validate_field("x", object(), InputField(ge=0))
    assert passed is False
    assert "comparable" in reason


@pytest.mark.parametrize("mutable", [[], {}, set()])
def test_raise_if_default_not_static_rejects_mutable(mutable: object) -> None:
    with pytest.raises(TypeError, match="mutable"):
        raise_if_default_not_static("Owner", "field", mutable)


def test_raise_if_default_not_static_allows_none_and_immutable() -> None:
    raise_if_default_not_static("Owner", "field", None)
    raise_if_default_not_static("Owner", "field", (1, 2))


def test_raise_if_default_invalid_checks_own_constraints() -> None:
    with pytest.raises(TypeError, match="constraints"):
        raise_if_default_invalid("Owner", "level", 9, InputField(default=9, le=1))


def test_raise_if_default_invalid_bypasses_sentinel_and_none() -> None:
    raise_if_default_invalid("Owner", "x", NO_DEFAULT, InputField(le=1))
    raise_if_default_invalid("Owner", "x", None, InputField(le=1))


def test_check_constraints_gives_the_reason_without_a_name() -> None:
    assert check_constraints(5, FieldInfo(le=3)) == "5 > le(3)"
    assert check_constraints(2, FieldInfo(le=3)) is None


def test_merge_constraints_counts_the_items_of_an_array() -> None:
    schema: dict[str, Any] = {"type": "array", "items": {"type": "number"}}
    merge_constraints(schema, FieldInfo(min_length=2, max_length=4))
    assert schema["minItems"] == 2
    assert schema["maxItems"] == 4
    assert "minLength" not in schema


def test_merge_constraints_counts_the_items_of_a_nullable_array() -> None:
    schema: dict[str, Any] = {"anyOf": [{"type": "array"}, {"type": "null"}]}
    merge_constraints(schema, FieldInfo(max_length=4))
    assert schema["maxItems"] == 4


def test_merge_constraints_counts_the_characters_of_a_string() -> None:
    schema: dict[str, Any] = {"type": "string"}
    merge_constraints(schema, FieldInfo(min_length=1, max_length=8))
    assert schema["minLength"] == 1
    assert schema["maxLength"] == 8


@dataclass(frozen=True)
class _UnitFieldInfo(FieldInfo):
    unit: str | None = None

    def schema_extras(self) -> dict[str, Any]:
        return {"x-reactor-unit": self.unit} if self.unit else {}


@dataclass(frozen=True)
class _BadExtrasInfo(FieldInfo):
    def schema_extras(self) -> dict[str, Any]:
        return {"unit": "rad"}


def test_merge_constraints_adds_the_extras_of_a_subclass() -> None:
    schema: dict[str, Any] = {"type": "number"}
    merge_constraints(schema, _UnitFieldInfo(ge=0.0, unit="rad"))
    assert schema["x-reactor-unit"] == "rad"
    assert schema["minimum"] == 0.0


def test_merge_constraints_refuses_an_extra_outside_the_prefix() -> None:
    with pytest.raises(ValueError, match="x-reactor-"):
        merge_constraints({"type": "number"}, _BadExtrasInfo())


def test_check_constraints_passes_none() -> None:
    assert check_constraints(None, FieldInfo(ge=0, min_length=2, choices=["a"])) is None
