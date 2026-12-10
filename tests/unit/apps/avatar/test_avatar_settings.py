"""The class settings of a ReactorAvatarApp, checked when it is defined and instantiated."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image
from tests.unit.apps.avatar.avatar_harness import Face

from reactor_runtime.apps.avatar import AvatarInput, AvatarOutput, ReactorAvatarApp


class Unpaced(ReactorAvatarApp):
    frames_per_call = 4

    def generate(self, input: AvatarInput) -> AvatarOutput:
        raise NotImplementedError


class Uncalled(ReactorAvatarApp):
    fps = 25

    def generate(self, input: AvatarInput) -> AvatarOutput:
        raise NotImplementedError


class Uneven(Face):
    fps = 7


def test_fps_and_frames_per_call_are_required() -> None:
    with pytest.raises(TypeError, match="must declare fps"):
        Unpaced()
    with pytest.raises(TypeError, match="must declare frames_per_call"):
        Uncalled()


def test_the_rates_must_be_whole_samples_per_frame() -> None:
    with pytest.raises(TypeError, match="whole number of samples per frame"):
        Uneven()


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("frames_per_call", 0),
        ("frames_per_call", 2.5),
        ("sample_rate", -1),
        ("lookahead", "yes"),
        ("default_portrait", 3),
        ("speech_lead_s", 0),
        ("listen_after_s", float("inf")),
    ],
)
def test_a_setting_of_the_wrong_type_or_range_is_refused_at_definition(
    name: str, value: object
) -> None:
    with pytest.raises(TypeError, match=name):
        type("Bad", (Face,), {name: value})


def test_the_buffer_holds_the_speech_lead_and_two_calls() -> None:
    class Buffered(Face):
        pass

    Buffered()

    assert Buffered.buffer_size == 75 + 10


def test_the_default_portrait_loads_when_the_class_is_built(tmp_path: Path) -> None:
    path = tmp_path / "portrait.png"
    out = io.BytesIO()
    Image.new("RGB", (6, 4)).save(out, format="PNG")
    path.write_bytes(out.getvalue())

    class Portrayed(Face):
        default_portrait = str(path)

    app = Portrayed()
    assert app._avatar.default_portrait is not None
    assert app._avatar.default_portrait.shape == (4, 6, 3)


def test_a_default_portrait_that_does_not_load_stops_the_model(tmp_path: Path) -> None:
    class Missing(Face):
        default_portrait = str(tmp_path / "missing.png")

    with pytest.raises(ValueError, match="default_portrait"):
        Missing()


def test_a_model_subclass_may_not_reuse_the_class_s_private_names() -> None:
    with pytest.raises(TypeError, match="_avatar"):
        type("Clash", (Face,), {"_avatar": None})
