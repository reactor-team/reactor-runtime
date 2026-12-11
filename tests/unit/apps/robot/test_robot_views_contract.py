"""A ReactorRobotApp declares a ``<camera>_view`` output for each camera its ``views`` names.

Every class is declared inside its test, after the registries are cleared, so
the outputs its declaration registers are the only ones the contract reads.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from reactor_runtime import Audio, MediaInput, Output, Video
from reactor_runtime.apps.robot import ReactorRobotApp
from reactor_runtime.apps.robot.views import view_name, view_output
from reactor_runtime.core.values import TrackDirection, TrackKind
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.interface.model.schema import track_schema
from reactor_runtime.interface.tracks import OUTPUT_REGISTRY
from reactor_runtime.interface.tracks.input import INPUT_REGISTRY


class Cameras(MediaInput):
    scene: Video
    wrist: Video
    mic: Audio


class ClashingCameras(MediaInput):
    scene: Video
    scene_view: Video


class LateClashingCameras(MediaInput):
    top: Video
    scene: Video
    scene_view: Video


class NumberedCameras(MediaInput):
    cam_1: Video
    cam1: Video


# Their inputs would otherwise stay registered for every later test in the
# process, where scene_view clashes with the scene_view output a view declares;
# the tests that use them register them themselves.
for _media in (ClashingCameras, LateClashingCameras, NumberedCameras):
    INPUT_REGISTRY.pop(_media.__name__)


@pytest.fixture(autouse=True)
def _isolated(isolate_interface_registries: None, register: Callable[..., None]) -> None:
    register(Cameras)


def test_every_camera_gets_a_video_output_named_after_it_by_default() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras

    tracks = ModelContract.of(Policy).tracks

    assert view_name("scene") == "scene_view"
    assert list(tracks) == ["scene", "wrist", "mic", "scene_view", "wrist_view"]
    for name in ("scene_view", "wrist_view"):
        assert tracks[name].kind is TrackKind.VIDEO
        assert tracks[name].direction is TrackDirection.OUT
    assert list(Policy.view_outputs()) == ["scene", "wrist"]
    assert set(Policy.view_outputs()["scene"].__tracks__) == {"scene_view"}


def test_the_views_are_outputs_in_the_rendered_schema() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras

    class Declared(Output):
        scene_view: Video

    declared = track_schema(Declared.__tracks__["scene_view"])
    schema = ModelContract.of(Policy).render_schema(name="policy")

    assert set(schema.tracks) == {"scene", "wrist", "mic", "scene_view", "wrist_view"}
    assert schema.tracks["scene_view"] == declared


def test_views_naming_one_camera_adds_only_its_view() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras
        views = ("scene",)

    tracks = ModelContract.of(Policy).tracks

    assert [name for name in tracks if name.endswith("_view")] == ["scene_view"]
    assert list(Policy.view_outputs()) == ["scene"]


def test_views_keep_the_order_the_cameras_are_declared_in() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras
        views = ("wrist", "scene")

    assert list(Policy.view_outputs()) == ["scene", "wrist"]


def test_empty_views_add_no_output() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras
        views = ()

    assert list(ModelContract.of(Policy).tracks) == ["scene", "wrist", "mic"]
    assert Policy.view_outputs() == {}


def test_a_class_without_cameras_has_no_views() -> None:
    class Policy(ReactorRobotApp):
        pass

    tracks = ModelContract.of(Policy).tracks
    assert all(info.direction is TrackDirection.IN for info in tracks.values())
    assert Policy.view_outputs() == {}


def test_no_track_is_both_an_input_and_an_output() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras

    tracks = ModelContract.of(Policy).tracks
    inputs = {name for name, info in tracks.items() if info.direction is TrackDirection.IN}
    outputs = {name for name, info in tracks.items() if info.direction is TrackDirection.OUT}

    assert inputs == {"scene", "wrist", "mic"}
    assert outputs == {"scene_view", "wrist_view"}
    assert not inputs & outputs


def test_a_view_named_like_an_input_fails_when_the_class_is_defined(
    register: Callable[..., None],
) -> None:
    register(ClashingCameras)
    with pytest.raises(TypeError, match="declares an input named 'scene_view'"):

        class Policy(ReactorRobotApp):
            media: ClashingCameras


def test_leaving_the_clashing_camera_out_of_views_is_accepted(
    register: Callable[..., None],
) -> None:
    register(ClashingCameras)

    class Policy(ReactorRobotApp):
        media: ClashingCameras
        views = ("scene_view",)

    assert list(Policy.view_outputs()) == ["scene_view"]
    assert "scene_view_view" in ModelContract.of(Policy).tracks


def test_a_class_whose_views_fail_registers_none_of_them(
    register: Callable[..., None],
) -> None:
    register(LateClashingCameras)
    before = dict(OUTPUT_REGISTRY)
    with pytest.raises(TypeError, match="declares an input named 'scene_view'"):

        class Policy(ReactorRobotApp):
            media: LateClashingCameras

    assert "PolicyTopView" not in OUTPUT_REGISTRY
    assert dict(OUTPUT_REGISTRY) == before


def test_two_cameras_whose_views_take_one_class_name_fail(
    register: Callable[..., None],
) -> None:
    register(NumberedCameras)
    before = dict(OUTPUT_REGISTRY)
    with pytest.raises(TypeError, match="cameras 'cam_1' and 'cam1' as the same output"):

        class Policy(ReactorRobotApp):
            media: NumberedCameras

    assert dict(OUTPUT_REGISTRY) == before


def test_the_views_cannot_be_changed_through_view_outputs() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras

    with pytest.raises(TypeError):
        Policy.view_outputs()["mic"] = Policy.view_outputs()["scene"]  # type: ignore[ty:invalid-assignment]  # the refused write under test


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ("scene", "must be None or a collection of camera names"),
        (3, "must be None or a collection of camera names"),
        ((name for name in ("scene",)), "must be None or a collection of camera names"),
        (("arm",), "names 'arm', which is not one of its cameras"),
        (("mic",), "names 'mic', which is not one of its cameras"),
        ((1,), "names 1, which is not one of its cameras"),
        (("scene", "scene"), "names the camera 'scene' more than once"),
    ],
)
def test_a_views_setting_that_is_not_cameras_fails_when_the_class_is_defined(
    setting: object, message: str
) -> None:
    with pytest.raises(TypeError, match=message):

        class Policy(ReactorRobotApp):
            media: Cameras
            views = setting


def test_a_view_that_would_replace_an_output_of_the_same_name_fails() -> None:
    class PolicySceneView(Output):
        telemetry: Video

    with pytest.raises(TypeError, match="'PolicySceneView', but an output of that name"):

        class Policy(ReactorRobotApp):
            media: Cameras

    assert OUTPUT_REGISTRY["PolicySceneView"] is PolicySceneView


def test_a_class_redefined_under_the_same_name_replaces_its_own_views() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras

    first = Policy.view_outputs()["scene"]

    class Policy(ReactorRobotApp):
        media: Cameras

    assert Policy.view_outputs()["scene"] is not first


def test_a_subclass_reads_its_own_views() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras
        views = ("scene",)

    class Blind(Policy):
        views = ()

    assert list(Policy.view_outputs()) == ["scene"]
    assert Blind.view_outputs() == {}


def test_a_view_output_carries_one_frame_of_its_camera() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras

    view = Policy.view_outputs()["wrist"]
    frame = object()

    assert issubclass(view, Output)
    assert vars(view(wrist_view=frame))["wrist_view"] is frame
    with pytest.raises(TypeError, match="expects payloads for"):
        view(scene_view=frame)


def test_a_view_output_sends_the_capture_stamp_in_the_frame_metadata() -> None:
    class Policy(ReactorRobotApp):
        media: Cameras

    view = Policy.view_outputs()["wrist"]
    frame = object()

    stamped = view_output(view, "wrist", frame, 1_712_345_678_901)
    assert vars(stamped)["wrist_view"] is frame
    assert stamped.__metadata__ == {"wrist_view": {"capture_time_us": 1_712_345_678_901}}
    unstamped = view_output(view, "wrist", frame)
    assert vars(unstamped)["wrist_view"] is frame
    assert unstamped.__metadata__ == {}
