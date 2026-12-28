import pytest

from reactor_runtime.artifacts import check_file_name, check_path
from reactor_runtime.artifacts.names import overlapping

_BROKEN = [
    "",
    "/clips",
    "clips/",
    "clips//7",
    "..",
    "clips/../7",
    ".",
    "clips/./7",
    "clip 7",
    "clips\\7",
    "clips/é",
    "clips/7\n",
    "a" * 129,
    "/".join("a" * 9),
    7,
]


@pytest.mark.parametrize("name", ["7", "clips/7", "a.b_c-D/..hidden", "a" * 128, "/".join("a" * 8)])
def test_a_path_and_a_file_name_take_up_to_eight_plain_segments(name: str) -> None:
    check_path(name)
    check_file_name(name)


@pytest.mark.parametrize("name", _BROKEN)
def test_a_path_or_file_name_that_breaks_a_rule_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match=r"^artifact path"):
        check_path(name)
    with pytest.raises(ValueError, match=r"^artifact file name"):
        check_file_name(name)


def test_only_the_record_at_the_top_of_an_artifact_is_reserved() -> None:
    for name in ("artifact.json", "artifact.json/clip.mp4"):
        with pytest.raises(ValueError, match="reserved"):
            check_file_name(name)
    check_file_name("meta/artifact.json")
    check_file_name(".artifact.json.tmp")
    check_path("artifact.json")


@pytest.mark.parametrize(
    ("name", "taken", "found"),
    [
        ("clips/7", "clips/7", True),
        ("clips/7/a", "clips/7", True),
        ("clips", "clips/7", True),
        ("clips/70", "clips/7", False),
        ("clip", "clips/7", False),
    ],
)
def test_names_overlap_when_one_equals_or_holds_the_other(
    name: str, taken: str, found: bool
) -> None:
    assert overlapping(name, ["other", taken]) == (taken if found else None)
