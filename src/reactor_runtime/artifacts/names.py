"""The rules an artifact's path and its files' names follow."""

from __future__ import annotations

import re
from collections.abc import Iterable

RECORD_FILE = "artifact.json"
"""The file that describes an artifact, written by the runtime."""

MAX_SEGMENTS = 8
"""The most segments an artifact's path has, and a file's name too."""

_SEGMENT_RE = re.compile(r"[A-Za-z0-9._-]{1,128}")


def check_path(path: str) -> None:
    """Refuse an artifact path that breaks the rules.

    A path is 1 to 8 segments joined by ``/``. A segment is 1 to 128 letters,
    digits, ``.``, ``_`` or ``-``, and is not ``.`` or ``..``.

    Raises:
        ValueError: *path* breaks a rule.
    """
    _check("artifact path", path)


def check_file_name(name: str) -> None:
    """Refuse the name of a file in an artifact that breaks the rules.

    A name follows the rules of :func:`check_path`, so a file can sit in a folder
    of its artifact. ``artifact.json`` is reserved, also as a folder.

    Raises:
        ValueError: *name* breaks a rule.
    """
    _check("artifact file name", name)
    if overlapping(name, [RECORD_FILE]) is not None:
        raise ValueError(f"artifact file name {name!r} is reserved for the runtime")


def overlapping(name: str, taken: Iterable[str]) -> str | None:
    """Return the first of *taken* that *name* equals, sits inside, or contains.

    ``clips/8`` sits inside ``clips``: with both, the address ``clips/8`` would
    name an artifact, and also the file ``8`` of the artifact ``clips``.
    """
    for other in taken:
        if name == other or name.startswith(f"{other}/") or other.startswith(f"{name}/"):
            return other
    return None


def _check(what: str, value: str) -> None:
    segments = value.split("/") if isinstance(value, str) else []
    if (
        not 1 <= len(segments) <= MAX_SEGMENTS
        or any(_SEGMENT_RE.fullmatch(segment) is None for segment in segments)
        or not {".", ".."}.isdisjoint(segments)
    ):
        raise ValueError(
            f"{what} {value!r} must be 1 to {MAX_SEGMENTS} segments joined by '/', "
            "each of 1 to 128 letters, digits, '.', '_' or '-', and not '.' or '..'"
        )
