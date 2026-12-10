"""Talking avatars: speech goes in, the face saying it comes out. Experimental.

A model subclasses :class:`ReactorAvatarApp`, declares ``fps`` and
``frames_per_call``, and writes ``load()`` and ``generate()``. The class runs
the rest over WebRTC, in LiveKit rooms, and in stepped sessions. See
:class:`ReactorAvatarApp` for the contract it serves, and the
``skills/avatar-app`` skill for how to build on it.

The portrait is decoded with Pillow and ``pillow-heif``, which come with the
``reactor-runtime[avatar]`` extra; importing this package without them raises
:class:`ImportError`.
"""

try:
    import PIL  # noqa: F401
    import pillow_heif  # noqa: F401
except ImportError as error:
    raise ImportError(
        "reactor_runtime.apps.avatar decodes portraits with Pillow and pillow-heif: list "
        "reactor-runtime[avatar] in the model's requirements"
    ) from error

from reactor_runtime.apps.avatar.app import ReactorAvatarApp
from reactor_runtime.apps.avatar.contract import (
    AvatarControls,
    AvatarInput,
    AvatarInterrupt,
    AvatarOutput,
)

__all__ = [
    "AvatarControls",
    "AvatarInput",
    "AvatarInterrupt",
    "AvatarOutput",
    "ReactorAvatarApp",
]
