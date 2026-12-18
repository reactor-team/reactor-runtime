"""A ReactorRobotApp names its robot with ``embodiment``, and uses only that robot's cameras."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from reactor_runtime import MediaInput, Video
from reactor_runtime.apps.robot import DROID, Embodiment, ReactorRobotApp


class WristAndExterior(MediaInput):
    wrist: Video
    exterior_1: Video


class WristAndScene(MediaInput):
    wrist: Video
    scene: Video


@pytest.fixture(autouse=True)
def _isolated(isolate_interface_registries: None, register: Callable[..., None]) -> None:
    register(WristAndExterior, WristAndScene)


def test_droid_has_a_wrist_camera_and_two_exterior_cameras() -> None:
    assert DROID.name == "droid"
    assert DROID.cameras == ("wrist", "exterior_1", "exterior_2")


def test_a_class_may_use_a_subset_of_the_embodiment_cameras() -> None:
    class Policy(ReactorRobotApp):
        media: WristAndExterior
        embodiment = DROID

    assert Policy.embodiment is DROID


def test_a_class_without_embodiment_takes_any_camera() -> None:
    class Policy(ReactorRobotApp):
        media: WristAndScene

    assert Policy.embodiment is None


def test_a_camera_outside_the_embodiment_fails_when_the_class_is_defined() -> None:
    with pytest.raises(TypeError, match=r"Policy declares a camera named 'scene'.*'droid'"):

        class Policy(ReactorRobotApp):
            media: WristAndScene
            embodiment = DROID


def test_an_embodiment_that_is_not_one_fails_when_the_class_is_defined() -> None:
    with pytest.raises(TypeError, match=r"Policy.embodiment must be an Embodiment or None"):

        class Policy(ReactorRobotApp):
            media: WristAndExterior
            embodiment = "droid"


def test_a_camera_on_an_embodiment_without_cameras_says_so() -> None:
    blind = Embodiment(name="blind", cameras=())

    with pytest.raises(
        TypeError, match=r"camera named 'wrist'.*'blind' embodiment.*it declares no cameras$"
    ):

        class Policy(ReactorRobotApp):
            media: WristAndScene
            embodiment = blind


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"name": ""}, ValueError, "name must not be empty"),
        ({"name": 3}, TypeError, "name must be a string"),
        ({"cameras": "wrist"}, TypeError, "must be a tuple"),
        ({"cameras": ["wrist"]}, TypeError, "must be a tuple"),
        ({"cameras": {"wrist"}}, TypeError, "must be a tuple"),
        ({"cameras": ("wrist", "wrist")}, ValueError, "names a camera twice"),
        ({"cameras": ("",)}, ValueError, "camera name must not be empty"),
    ],
)
def test_bad_values_are_refused(kwargs: dict[str, Any], error: type[Exception], match: str) -> None:
    values: dict[str, Any] = {"name": "arm", "cameras": ("wrist",), **kwargs}

    with pytest.raises(error, match=match):
        Embodiment(**values)
