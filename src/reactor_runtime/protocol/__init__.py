"""Wire protocol: typed messages and the codec that frames them.

The runtime speaks the generated ``reactor_wire.v1`` messages natively, and
encodes them on the wire as binary protobuf (wire version ``v1``). Pick a
codec with :func:`select`.
"""

from reactor_runtime.protocol.base import (
    Channel,
    ClientMessage,
    Codec,
    Direction,
    Message,
    ProtocolVersion,
    ServerMessage,
    UnsupportedMessageError,
    logical_channel,
    select,
)

__all__ = [
    "Channel",
    "ClientMessage",
    "Codec",
    "Direction",
    "Message",
    "ProtocolVersion",
    "ServerMessage",
    "UnsupportedMessageError",
    "logical_channel",
    "select",
]
