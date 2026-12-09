"""A ReactorApp class's ``manifest``: the reactor.yaml settings it brings, checked when defined."""

from collections.abc import Mapping
from typing import Any, ClassVar

import pytest

from reactor_runtime import ReactorApp


def test_a_class_may_bring_its_livekit_block() -> None:
    class Talker(ReactorApp):
        manifest: ClassVar[Mapping[str, Any]] = {
            "livekit": {
                "rpc": [{"method": "lk.clear_buffer", "command": "clear_buffer"}],
                "media_inputs": {"lk.audio_stream": "agent_audio"},
            }
        }

    assert "livekit" in Talker.manifest


def test_a_subclass_inherits_its_bases_manifest() -> None:
    class Talker(ReactorApp):
        manifest: ClassVar[Mapping[str, Any]] = {"livekit": {"topics": ["avatar"]}}

    class Named(Talker):
        pass

    assert Named.manifest is Talker.manifest


@pytest.mark.parametrize("key", ["max_batch", "sessions", "model_server", "recording", "import"])
def test_a_class_cannot_set_a_deployment_setting(key: str) -> None:
    with pytest.raises(TypeError, match=rf"Deployed\.manifest sets '{key}', which a class cannot"):

        class Deployed(ReactorApp):
            manifest: ClassVar[Mapping[str, Any]] = {key: 1}


@pytest.mark.parametrize("value", [["livekit"], None])
def test_a_manifest_that_is_not_a_mapping_is_refused(value: Any) -> None:
    class Talker(ReactorApp):
        manifest: ClassVar[Mapping[str, Any]] = {"livekit": {"topics": ["avatar"]}}

    with pytest.raises(TypeError, match=r"Listed\.manifest must be a mapping"):

        class Listed(Talker):
            manifest = value


@pytest.mark.parametrize(
    ("block", "reason"),
    [
        (True, r"Shaped\.manifest\.livekit must be a mapping"),
        ({"rpc": {"method": "m"}}, r"Shaped\.manifest\.livekit\.rpc must be a list"),
        ({"rpc": [{"method": "m"}]}, "exactly one of"),
        ({"topics": "avatar"}, r"Shaped\.manifest\.livekit\.topics must be a list"),
        ({"media_inputs": ["lk.audio_stream"]}, "media_inputs must map"),
    ],
)
def test_a_livekit_block_of_the_wrong_shape_is_refused_when_the_class_is_defined(
    block: Any, reason: str
) -> None:
    with pytest.raises(TypeError, match=reason):

        class Shaped(ReactorApp):
            manifest: ClassVar[Mapping[str, Any]] = {"livekit": block}


def test_a_mixins_malformed_block_is_refused_when_the_model_class_is_defined() -> None:
    class Signals:
        manifest: ClassVar[Mapping[str, Any]] = {"livekit": {"topics": "avatar"}}

    with pytest.raises(TypeError, match=r"Signals\.manifest\.livekit\.topics"):

        class Mixed(Signals, ReactorApp):
            pass
