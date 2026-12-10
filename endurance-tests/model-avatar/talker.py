"""A fake talking avatar for the endurance suite: solid frames, numbered by the call."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from reactor_runtime.apps.avatar import AvatarInput, AvatarOutput, ReactorAvatarApp


class Talker(ReactorAvatarApp):
    """Renders every call at once: a frame shaded by the call, as small as video allows."""

    fps = 25
    frames_per_call = 10
    default_portrait = "portrait.png"

    def load(self, config_path: Path | None) -> None:
        """Nothing to load: the frames are made, not rendered."""

    def generate(self, input: AvatarInput) -> AvatarOutput:
        """Return a call's worth of frames, brighter while the avatar speaks."""
        shade = 200 if input.kind == "speech" else 60
        frames = np.full((self.frames_per_call or 0, 32, 32, 3), shade, dtype=np.uint8)
        return AvatarOutput(frames=frames)
