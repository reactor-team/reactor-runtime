"""A fake talking avatar for the endurance suite: solid frames, numbered by the call."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from reactor_runtime.apps.avatar import (
    AvatarInput,
    AvatarInterrupt,
    AvatarOutput,
    ReactorAvatarApp,
)

FLUSH = os.environ.get("ENDURANCE_AVATAR_FLUSH", "all")
"""What on_interrupt() flushes: ``all`` (the class's default), ``audio`` or ``none``."""


class Talker(ReactorAvatarApp):
    """Renders every call at once: a frame shaded by the call, as small as video allows."""

    fps = 25
    chunk_frames = 10
    default_portrait = "portrait.png"

    def load(self, config_path: Path | None) -> None:
        """Nothing to load: the frames are made, not rendered."""

    def generate(self, input: AvatarInput) -> AvatarOutput:
        """Return a chunk of frames, brighter while the avatar speaks."""
        shade = 200 if input.kind == "speech" else 60
        frames = np.full((self.chunk_frames or 0, 32, 32, 3), shade, dtype=np.uint8)
        return AvatarOutput(frames=frames)

    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        """Flush what ``ENDURANCE_AVATAR_FLUSH`` names, so each way an interrupt ends is churned."""
        if FLUSH == "audio":
            self.output.flush(hold=True, tracks=["main_audio"])
        elif FLUSH != "none":
            super().on_interrupt(interrupt)
