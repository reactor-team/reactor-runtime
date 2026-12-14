"""Map a client's WebRTC transport version to the wire codec it speaks.

A client declares one version at the handshake — its WebRTC transport version,
on the ``Reactor-WebRTC-Version`` header. The wire codec on the data channel is
a function of that single axis, not a second number the client sends: each
transport generation pins the codec it carries. This module is the one place
that mapping lives, so the transport version stays the only negotiated knob.
"""

from __future__ import annotations

from reactor_runtime.protocol import ProtocolVersion

TRANSPORT_NAME = "webrtc"
"""The WebRTC transport's name, on its connections and in the session descriptor."""

TRANSPORT_VERSION = "1.0"
"""The WebRTC transport version this runtime serves."""

DEFAULT_PROTOCOL_VERSION = ProtocolVersion.V1
"""The codec assumed when a client declares no recognised transport version.

An absent or unknown transport version falls back to it, so the connection
still negotiates and speaks binary protobuf from its first frame.
"""

_TRANSPORT_TO_PROTOCOL: dict[str, ProtocolVersion] = {
    TRANSPORT_VERSION: ProtocolVersion.V1,
}


def protocol_for_transport(transport_version: str | None) -> ProtocolVersion:
    """Return the wire codec a client's WebRTC transport version pins.

    Args:
        transport_version: The ``Reactor-WebRTC-Version`` declared at the
            handshake, or ``None`` when the client sends none.

    Returns:
        The codec to speak on the connection. An absent or unrecognised
        version falls back to :data:`DEFAULT_PROTOCOL_VERSION`.
    """
    if transport_version is None:
        return DEFAULT_PROTOCOL_VERSION
    return _TRANSPORT_TO_PROTOCOL.get(transport_version, DEFAULT_PROTOCOL_VERSION)
