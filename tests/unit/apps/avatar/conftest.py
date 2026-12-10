"""Fixtures for the avatar tests; the harness itself is in ``avatar_harness``."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from reactor_runtime.apps.avatar import contract


@pytest.fixture(autouse=True)
def _avatar_registries(isolate_interface_registries: None, register: Callable[..., None]) -> None:
    """Keep each test's classes apart, with the avatar's own tracks and messages registered."""
    register(
        contract.AvatarSpeech,
        contract.AvatarMedia,
        contract.PlaybackStarted,
        contract.PlaybackFinished,
        contract.AvatarState,
        contract.AvatarFailed,
    )
