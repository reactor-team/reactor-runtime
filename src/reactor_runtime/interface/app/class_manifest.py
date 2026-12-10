"""The reactor.yaml settings a model class brings itself, in its ``manifest`` class attribute.

A class may set only the settings that describe the model rather than one
deployment of it: today, the ``livekit`` block. :func:`class_livekit_layers`
reads the block each class of a model's MRO sets, checking every
``manifest`` on the way, so the check when a class is defined and the merge
when the model loads read the classes the same way.
"""

from __future__ import annotations

from collections.abc import Mapping

from reactor_runtime.core.service import LiveKitBlockError, LiveKitConfig

CLASS_MANIFEST_KEYS = frozenset({"livekit"})
"""The ``runtime`` settings a class may bring in its ``manifest``: those that
describe the model rather than one deployment of it."""


def class_livekit_layers(cls: type) -> list[LiveKitConfig]:
    """Return the ``livekit`` block each class in the MRO of *cls* sets itself, bases first.

    Only a class that sets ``manifest`` in its own body contributes a layer;
    one that inherits it adds nothing again.

    Raises:
        TypeError: A class's ``manifest`` is not a mapping, sets a key a class
            cannot set, or holds a ``livekit`` block of the wrong shape. The
            message names the class and the key or entry at fault.
    """
    layers: list[LiveKitConfig] = []
    for klass in reversed(cls.__mro__):
        if "manifest" not in vars(klass):
            continue
        own = vars(klass)["manifest"]
        if not isinstance(own, Mapping):
            raise TypeError(f"{klass.__name__}.manifest must be a mapping")
        for key in own:
            if key not in CLASS_MANIFEST_KEYS:
                raise TypeError(
                    f"{klass.__name__}.manifest sets {key!r}, which a class cannot set; it sets "
                    f"{', '.join(sorted(CLASS_MANIFEST_KEYS))}, and deployment settings such as "
                    "max_batch go in reactor.yaml"
                )
        if "livekit" in own:
            try:
                layers.append(
                    LiveKitConfig.parse(own["livekit"], f"{klass.__name__}.manifest.livekit")
                )
            except LiveKitBlockError as error:
                raise TypeError(str(error)) from None
    return layers
