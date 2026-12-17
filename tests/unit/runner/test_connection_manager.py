import logging
import sys
import threading
from collections.abc import Callable, Collection
from typing import cast

import pytest

from reactor_runtime.core import (
    ClientTrackDirection,
    Connection,
    ConnectionCapabilities,
    ConnectionOrigin,
    ConnId,
    FrameStage,
    MediaBundle,
    MediaChunk,
    MessageStage,
    SessionEvent,
    SessionState,
    TrackKind,
    Transition,
    TransportReading,
    TransportStatsSource,
    TransportTrackReading,
)
from reactor_runtime.protocol import Channel, ProtocolVersion
from reactor_runtime.runner import ConnectionManager, SessionStateMachine
from reactor_runtime.transport import ConnectionIdClaimedError, ConnectionsExhaustedError
from reactor_runtime.transport.router import CONN_ID_MAX, MINTED_CONN_ID_MIN


class FakeConnection:
    """A shape-conforming stand-in that records what the manager calls on it.

    *on_outbound* runs at the head of every outbound call, so a test can make a
    connection act on the manager — drop a peer, or raise — from inside a
    fan-out that is iterating the registry.
    """

    def __init__(
        self,
        cid: int,
        *,
        capabilities: ConnectionCapabilities | None = None,
        protocol_version: ProtocolVersion = ProtocolVersion.V1,
        on_outbound: Callable[[], None] | None = None,
    ) -> None:
        self.id = ConnId(cid)
        self.capabilities = capabilities or ConnectionCapabilities(
            carries_video=True, carries_audio=True
        )
        self.protocol_version = protocol_version
        self.messages: list[bytes] = []
        self.control: list[bytes] = []
        self.media: list[MediaChunk] = []
        self.resumed: list[str] = []
        self.paused: list[str] = []
        self.closed = False
        self.flushed = False
        self.media_rate: float | None = None
        self.media_depth: int | None = None
        self._on_outbound = on_outbound

    def _outbound(self) -> None:
        if self._on_outbound is not None:
            self._on_outbound()

    max_message_size = 64 * 1024 * 1024
    message_chunking = True

    async def send_step_result(self, payload: bytes) -> bool:
        self.send_message(payload)
        return True

    def send_message(self, payload: bytes) -> None:
        self._outbound()
        self.messages.append(payload)

    def send_control(self, payload: bytes) -> None:
        self._outbound()
        self.control.append(payload)

    def send_media(self, chunk: MediaChunk) -> None:
        self._outbound()
        self.media.append(chunk)

    def flush_media(self, *, hold: bool = False, tracks: frozenset[str] | None = None) -> None:
        self._outbound()
        self.flushed = True

    def set_media_rate(self, fps: float) -> None:
        self._outbound()
        self.media_rate = fps

    def set_media_depth(self, depth: int) -> None:
        self._outbound()
        self.media_depth = depth

    def resume_track(self, name: str) -> None:
        self.resumed.append(name)

    def pause_track(self, name: str) -> None:
        self.paused.append(name)

    async def close(self) -> None:
        self.closed = True


class SilentConnection(FakeConnection):
    """A connection that discards what it is sent, for long concurrent runs.

    The recording fake accumulates one entry per call, which a fan-out spinning
    for the length of a churn loop turns into millions of them.
    """

    max_message_size = 64 * 1024 * 1024
    message_chunking = True

    async def send_step_result(self, payload: bytes) -> bool:
        self.send_message(payload)
        return True

    def send_message(self, payload: bytes) -> None:
        pass

    def send_media(self, chunk: MediaChunk) -> None:
        pass


def expect_state(sm: SessionStateMachine, state: SessionState) -> None:
    # The call boundary keeps the type checker from narrowing the property to a
    # single literal across the consecutive asserts of a walk.
    assert sm.current_state is state


def waiting_manager() -> tuple[ConnectionManager, SessionStateMachine]:
    sm = SessionStateMachine()
    sm.send(SessionEvent.INITIALIZATION_SUCCESS)
    sm.send(SessionEvent.START_SESSION)
    return ConnectionManager(state_machine=sm), sm


def test_fake_connection_conforms_to_the_protocol() -> None:
    assert isinstance(FakeConnection(1), Connection)


class MeasuredConnection(FakeConnection):
    """A fake whose transport samples its wire."""

    def __init__(self, cid: int, reading: TransportReading | None) -> None:
        super().__init__(cid)
        self.latest_reading = reading


def test_transport_readings_come_from_connections_that_measure_their_wire() -> None:
    cm, _ = waiting_manager()
    reading = TransportReading(metrics={"connection_rtt_ms": 50.0})
    # A transport that predates the capability has no latest_reading at all; it
    # is left out rather than failing the reading for everyone.
    cm.register(FakeConnection(1))
    cm.register(MeasuredConnection(2, reading))
    cm.register(MeasuredConnection(3, None))

    assert not isinstance(FakeConnection(1), TransportStatsSource)
    assert cm.transport_readings() == [(ConnId(2), reading)]


class TimedConnection(MeasuredConnection):
    """A fake whose transport also times each frame's stages."""

    def __init__(
        self, cid: int, reading: TransportReading, stages: dict[str, tuple[FrameStage, ...]]
    ) -> None:
        super().__init__(cid, reading)
        self.stages = stages
        self.takes = 0

    def take_frame_stages(self, tracks: Collection[str]) -> dict[str, tuple[FrameStage, ...]]:
        self.takes += 1
        taken = {t: s for t, s in self.stages.items() if t in tracks}
        self.stages = {t: s for t, s in self.stages.items() if t not in tracks}
        return taken


def test_reading_transport_readings_leaves_the_stage_window_alone() -> None:
    cm, _ = waiting_manager()
    video = TransportTrackReading("main_video", TrackKind.VIDEO, ClientTrackDirection.RECVONLY)
    pacing = FrameStage("output_pacing", total_ms=300.0, frames=10)
    conn = TimedConnection(2, TransportReading(tracks=(video,)), {"main_video": (pacing,)})
    cm.register(conn)

    cm.transport_readings()
    cm.transport_readings()

    assert conn.takes == 0


def test_each_tracks_stages_are_taken_once_onto_its_reading() -> None:
    cm, _ = waiting_manager()
    webcam = TransportTrackReading("webcam", TrackKind.VIDEO, ClientTrackDirection.SENDONLY)
    video = TransportTrackReading("main_video", TrackKind.VIDEO, ClientTrackDirection.RECVONLY)
    reading = TransportReading(tracks=(webcam, video))
    pacing = FrameStage("output_pacing", total_ms=300.0, frames=10)
    cm.register(TimedConnection(2, reading, {"main_video": (pacing,)}))

    [(cid, first)] = cm.take_stages()
    [(_, second)] = cm.take_stages()

    assert cid == ConnId(2)
    assert first.tracks[0].frame_stages == ()
    assert first.tracks[1].frame_stages == (pacing,)
    # The window started again with the first report.
    assert second == reading


def test_a_tracks_stages_wait_until_a_reading_carries_the_track() -> None:
    cm, _ = waiting_manager()
    video = TransportTrackReading("main_video", TrackKind.VIDEO, ClientTrackDirection.RECVONLY)
    webcam = TransportTrackReading("webcam", TrackKind.VIDEO, ClientTrackDirection.SENDONLY)
    delivery = FrameStage("delivery", total_ms=8.0, frames=10)
    conn = TimedConnection(2, TransportReading(tracks=(video,)), {"webcam": (delivery,)})
    cm.register(conn)

    [(_, before)] = cm.take_stages()
    assert before.tracks[0].frame_stages == ()

    # A later sample matches the track; its stages were kept for it.
    conn.latest_reading = TransportReading(tracks=(video, webcam))
    [(_, after)] = cm.take_stages()
    assert after.tracks[1].frame_stages == (delivery,)


def test_a_connection_without_a_reading_keeps_its_stages() -> None:
    cm, _ = waiting_manager()
    video = TransportTrackReading("main_video", TrackKind.VIDEO, ClientTrackDirection.RECVONLY)
    pacing = FrameStage("output_pacing", total_ms=300.0, frames=10)
    conn = TimedConnection(2, TransportReading(tracks=(video,)), {"main_video": (pacing,)})
    conn.latest_reading = None
    cm.register(conn)

    assert cm.take_stages() == []
    assert conn.takes == 0

    conn.latest_reading = TransportReading(tracks=(video,))
    [(_, reading)] = cm.take_stages()
    assert reading.tracks[0].frame_stages == (pacing,)


def test_new_conn_id_is_random_in_range_and_unique() -> None:
    cm, _ = waiting_manager()
    ids = [cm.new_conn_id("webrtc") for _ in range(50)]
    assert len(set(ids)) == 50
    assert all(5000 <= int(cid) <= 9999 for cid in ids)


def test_new_conn_id_mints_only_in_the_runtimes_range() -> None:
    assert (MINTED_CONN_ID_MIN, CONN_ID_MAX) == (5000, 9999)
    cm, _ = waiting_manager()
    ids = {int(cm.new_conn_id("room")) for _ in range(500)}
    assert min(ids) >= MINTED_CONN_ID_MIN


def test_claim_conn_id_accepts_an_id_below_the_runtimes_range() -> None:
    # A caller that mints its own ids keeps below 5000; its ids stay claimable.
    cm, _ = waiting_manager()
    assert cm.claim_conn_id(ConnId(1002), "webrtc")
    assert cm.claim_conn_id(ConnId(4999), "room")


def test_new_conn_id_is_not_reused_after_a_drop() -> None:
    cm, _ = waiting_manager()
    first = cm.new_conn_id("webrtc")
    cm.register(FakeConnection(first))
    cm.drop(first)
    # The dropped id stays claimed for the session, so no later mint returns it.
    later = {cm.new_conn_id("webrtc") for _ in range(100)}
    assert first not in later


def test_new_conn_id_raises_when_the_draw_keeps_colliding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A one-id range is used up after a single mint, so the next mint's draws all
    # collide and it refuses within the bounded attempts rather than spinning.
    monkeypatch.setattr("reactor_runtime.runner.connection_manager._MIN_CONN_ID", 1002)
    monkeypatch.setattr("reactor_runtime.runner.connection_manager._MAX_CONN_ID", 1002)
    cm, _ = waiting_manager()
    assert int(cm.new_conn_id("webrtc")) == 1002
    with pytest.raises(ConnectionsExhaustedError):
        cm.new_conn_id("webrtc")


def test_new_conn_id_still_mints_when_some_ids_are_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A dense but not full range still yields the free id within the attempt
    # bound: the allowance is not a lifetime cap, only a spin guard.
    monkeypatch.setattr("reactor_runtime.runner.connection_manager._MIN_CONN_ID", 1002)
    monkeypatch.setattr("reactor_runtime.runner.connection_manager._MAX_CONN_ID", 1003)
    cm, _ = waiting_manager()
    assert {int(cm.new_conn_id("webrtc")), int(cm.new_conn_id("webrtc"))} == {1002, 1003}


def test_new_conn_id_skips_an_id_another_transport_claimed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("reactor_runtime.runner.connection_manager._MIN_CONN_ID", 1002)
    monkeypatch.setattr("reactor_runtime.runner.connection_manager._MAX_CONN_ID", 1003)
    cm, _ = waiting_manager()
    cm.claim_conn_id(ConnId(1002), "webrtc")
    assert int(cm.new_conn_id("room")) == 1003


def test_claim_conn_id_refuses_an_id_another_transport_holds() -> None:
    cm, _ = waiting_manager()
    minted = cm.new_conn_id("room")
    with pytest.raises(ConnectionIdClaimedError) as refused:
        cm.claim_conn_id(minted, "webrtc")
    assert refused.value.conn_id == minted


def test_claim_conn_id_accepts_an_id_the_same_transport_holds() -> None:
    # A client's second offer on its own id is a reconnect, not a conflict.
    cm, _ = waiting_manager()
    cm.claim_conn_id(ConnId(5001), "webrtc")
    cm.claim_conn_id(ConnId(5001), "webrtc")
    minted = cm.new_conn_id("webrtc")
    cm.claim_conn_id(minted, "webrtc")


def test_a_claim_outlives_the_connection_that_made_it() -> None:
    cm, _ = waiting_manager()
    conn_id = cm.new_conn_id("room")
    cm.register(FakeConnection(conn_id))
    cm.drop(conn_id)
    with pytest.raises(ConnectionIdClaimedError):
        cm.claim_conn_id(conn_id, "webrtc")


@pytest.mark.asyncio
async def test_close_all_frees_every_claim_for_the_next_session() -> None:
    cm, _ = waiting_manager()
    conn_id = cm.new_conn_id("room")
    cm.register(FakeConnection(conn_id))
    await cm.close_all()
    # Session teardown clears the claims, so the next session starts fresh.
    cm.claim_conn_id(conn_id, "webrtc")


def test_first_connection_moves_session_to_streaming() -> None:
    cm, sm = waiting_manager()
    cm.register(FakeConnection(1))
    assert cm.count == 1
    assert sm.current_state is SessionState.STREAMING


def test_only_the_system_client_is_marked_in_the_journal_detail() -> None:
    cm, sm = waiting_manager()
    seen: list[Transition] = []
    sm.on_transition(seen.append)
    cm.register(FakeConnection(0), system=True)
    cm.register(FakeConnection(1002))
    cm.drop(ConnId(0))
    cm.drop(ConnId(1002))
    assert [(t.event, dict(t.detail)) for t in seen] == [
        (SessionEvent.CONNECTION_OPENED, {"conn_id": 0, "system": True}),
        (SessionEvent.CONNECTION_OPENED, {"conn_id": 1002}),
        (SessionEvent.CONNECTION_CLOSED, {"conn_id": 0, "system": True}),
        (SessionEvent.CONNECTION_CLOSED, {"conn_id": 1002}),
    ]


class OriginConnection(FakeConnection):
    """A connection that names the transport it comes from."""

    def __init__(self, cid: int, origin: ConnectionOrigin) -> None:
        super().__init__(cid)
        self.origin = origin


def test_a_connections_origin_rides_its_open_and_its_close() -> None:
    cm, sm = waiting_manager()
    seen: list[Transition] = []
    sm.on_transition(seen.append)
    cm.register(OriginConnection(4711, ConnectionOrigin(transport="room", system=True)))
    cm.register(OriginConnection(5120, ConnectionOrigin(transport="room", identity="agent-7f3a")))
    cm.register(OriginConnection(1002, ConnectionOrigin(transport="webrtc")))
    cm.drop(ConnId(5120))
    cm.drop(ConnId(4711))
    assert [(t.event, dict(t.detail)) for t in seen] == [
        (
            SessionEvent.CONNECTION_OPENED,
            {"conn_id": 4711, "system": True, "transport": "room"},
        ),
        (
            SessionEvent.CONNECTION_OPENED,
            {"conn_id": 5120, "transport": "room", "identity": "agent-7f3a"},
        ),
        (SessionEvent.CONNECTION_OPENED, {"conn_id": 1002, "transport": "webrtc"}),
        (
            SessionEvent.CONNECTION_CLOSED,
            {"conn_id": 5120, "transport": "room", "identity": "agent-7f3a"},
        ),
        (
            SessionEvent.CONNECTION_CLOSED,
            {"conn_id": 4711, "system": True, "transport": "room"},
        ),
    ]


def test_a_transports_system_connection_occupies_the_session() -> None:
    cm, sm = waiting_manager()
    cm.register(OriginConnection(4711, ConnectionOrigin(transport="room", system=True)))
    expect_state(sm, SessionState.STREAMING)
    cm.drop(ConnId(4711))
    expect_state(sm, SessionState.ORPHANED)


def test_a_connection_that_does_not_occupy_leaves_the_session_waiting() -> None:
    cm, sm = waiting_manager()
    seen: list[Transition] = []
    sm.on_transition(seen.append)
    cm.register(FakeConnection(0), system=True, occupies=False)
    assert cm.count == 1
    expect_state(sm, SessionState.WAITING)
    cm.drop(ConnId(0))
    assert cm.count == 0
    expect_state(sm, SessionState.WAITING)
    # The drop closes the connection the way it opened: both are self-loops.
    assert [(t.event, t.from_state, t.to_state) for t in seen] == [
        (SessionEvent.CONNECTION_OPENED, SessionState.WAITING, SessionState.WAITING),
        (SessionEvent.CONNECTION_CLOSED, SessionState.WAITING, SessionState.WAITING),
    ]


def test_a_connection_that_does_not_occupy_does_not_hold_the_session_streaming() -> None:
    cm, sm = waiting_manager()
    cm.register(FakeConnection(0), system=True, occupies=False)
    cm.register(FakeConnection(1002))
    expect_state(sm, SessionState.STREAMING)
    cm.drop(ConnId(1002))
    expect_state(sm, SessionState.ORPHANED)
    cm.drop(ConnId(0))
    expect_state(sm, SessionState.ORPHANED)


@pytest.mark.asyncio
async def test_close_all_forgets_which_connections_do_not_occupy() -> None:
    cm, sm = waiting_manager()
    cm.register(FakeConnection(0), system=True, occupies=False)
    await cm.close_all()
    sm.send(SessionEvent.STOP_SESSION)
    sm.send(SessionEvent.CLEANUP_COMPLETE)
    sm.send(SessionEvent.START_SESSION)
    # In the next session the same id counts again unless it is registered as
    # not occupying.
    cm.register(FakeConnection(0), system=True)
    expect_state(sm, SessionState.STREAMING)


def test_additional_connection_does_not_re_enter_streaming() -> None:
    cm, sm = waiting_manager()
    seen: list[Transition] = []
    sm.on_transition(seen.append)
    cm.register(FakeConnection(1))
    cm.register(FakeConnection(2))
    assert cm.count == 2
    assert sm.current_state is SessionState.STREAMING
    events = [t.event for t in seen]
    assert events == [
        SessionEvent.CONNECTION_OPENED,
        SessionEvent.CONNECTION_OPENED,
    ]


def test_last_connection_out_moves_session_to_orphaned() -> None:
    cm, sm = waiting_manager()
    cm.register(FakeConnection(1))
    cm.register(FakeConnection(2))
    cm.drop(ConnId(2))
    assert cm.count == 1
    expect_state(sm, SessionState.STREAMING)
    cm.drop(ConnId(1))
    assert cm.count == 0
    expect_state(sm, SessionState.ORPHANED)


def test_last_drop_sends_one_connection_closed_and_orphans() -> None:
    cm, sm = waiting_manager()
    cm.register(FakeConnection(1))
    seen: list[SessionEvent] = []
    sm.on_transition(lambda t: seen.append(t.event))
    cm.drop(ConnId(1))
    assert seen == [SessionEvent.CONNECTION_CLOSED]
    assert sm.current_state is SessionState.ORPHANED


def test_dropping_unknown_connection_is_ignored() -> None:
    cm, sm = waiting_manager()
    cm.register(FakeConnection(1))
    seen: list[Transition] = []
    sm.on_transition(seen.append)
    cm.drop(ConnId(99))
    assert cm.count == 1
    assert seen == []


def test_re_registering_an_id_replaces_without_re_driving() -> None:
    cm, sm = waiting_manager()
    first = FakeConnection(1)
    cm.register(first)
    seen: list[Transition] = []
    sm.on_transition(seen.append)
    replacement = FakeConnection(1)
    cm.register(replacement)
    assert cm.count == 1
    assert seen == []
    cm.broadcast(lambda _version: b"hi")
    assert replacement.messages == [b"hi"]
    assert first.messages == []


def test_broadcast_reaches_every_connection() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.broadcast(lambda _version: b"payload")
    assert a.messages == [b"payload"]
    assert b.messages == [b"payload"]


def test_addressed_send_reaches_only_the_target() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.send(ConnId(2), lambda _version: b"only-b")
    assert a.messages == []
    assert b.messages == [b"only-b"]


def test_addressed_send_to_unknown_connection_is_ignored() -> None:
    cm, _ = waiting_manager()
    cm.register(FakeConnection(1))
    cm.send(ConnId(42), lambda _version: b"nowhere")


def test_send_control_reaches_only_the_target() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.send_control(ConnId(2), lambda _version: b"response")
    assert a.control == []
    assert b.control == [b"response"]


def test_send_control_to_unknown_connection_is_ignored() -> None:
    cm, _ = waiting_manager()
    cm.register(FakeConnection(1))
    cm.send_control(ConnId(42), lambda _version: b"response")


def test_send_response_routes_by_the_codec_channel() -> None:
    cm, _ = waiting_manager()
    conn = FakeConnection(1)
    cm.register(conn)
    cm.send_response(ConnId(1), lambda _v: (Channel.DATA, b"on-data"))
    cm.send_response(ConnId(1), lambda _v: (Channel.CONTROL, b"on-control"))
    assert conn.messages == [b"on-data"]
    assert conn.control == [b"on-control"]


def test_broadcast_response_routes_each_connection_by_its_codec_channel() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.broadcast_response(lambda _version: (Channel.CONTROL, b"notice"))
    assert a.control == b.control == [b"notice"]
    assert a.messages == b.messages == []


def test_resume_and_pause_forward_to_the_connection() -> None:
    cm, _ = waiting_manager()
    conn = FakeConnection(1)
    cm.register(conn)
    cm.resume_track(ConnId(1), "main_video")
    cm.pause_track(ConnId(1), "main_audio")
    assert conn.resumed == ["main_video"]
    assert conn.paused == ["main_audio"]


def test_media_skips_data_only_connections() -> None:
    cm, _ = waiting_manager()
    media = FakeConnection(1, capabilities=ConnectionCapabilities(carries_video=True))
    data_only = FakeConnection(
        2, capabilities=ConnectionCapabilities(carries_video=False, carries_audio=False)
    )
    cm.register(media)
    cm.register(data_only)
    chunk = MediaChunk(bundle=MediaBundle(), fps=30.0, n_frames=1)
    cm.broadcast_media(chunk)
    assert media.media == [chunk]
    assert data_only.media == []


def test_broadcast_media_aborts_between_connections() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    chunk = MediaChunk(bundle=MediaBundle(), fps=30.0, n_frames=1)
    # The abort flips once the first connection has media, so the second
    # never receives the chunk — the flush-mid-fan-out contract.
    sent = cm.broadcast_media(chunk, abort=lambda: len(a.media) > 0)
    assert a.media == [chunk]
    assert b.media == []
    assert sent == [ConnId(1)]


def test_flush_media_reaches_every_connection() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.flush_media()
    assert a.flushed
    assert b.flushed


def test_a_hold_flush_reaches_every_connection_as_a_hold() -> None:
    held: list[ConnId] = []

    class Holding(FakeConnection):
        def flush_media(self, *, hold: bool = False, tracks: frozenset[str] | None = None) -> None:
            if hold:
                held.append(self.id)

    cm, _ = waiting_manager()
    cm.register(Holding(1))
    cm.register(Holding(2))

    cm.flush_media(hold=True)

    assert held == [ConnId(1), ConnId(2)]


@pytest.mark.parametrize("hold", [False, True])
def test_a_flush_still_reaches_a_connection_without_the_hold_argument(hold: bool) -> None:
    # A hold flush falls back to a plain one: the picture is lost, the queue is not kept.
    class Unaware(FakeConnection):
        """A transport written before the hold flush: its flush takes no argument."""

        def flush_media(self) -> None:  # type: ignore[ty:invalid-method-override]  # the old shape under test
            self.flushed = True

    cm, _ = waiting_manager()
    conn = Unaware(1)
    cm.register(cast(Connection, conn))

    cm.flush_media(hold=hold)

    assert conn.flushed


def test_a_flush_of_some_tracks_reaches_every_connection_with_them() -> None:
    flushed: list[tuple[bool, frozenset[str] | None]] = []

    class Tracking(FakeConnection):
        def flush_media(self, *, hold: bool = False, tracks: frozenset[str] | None = None) -> None:
            flushed.append((hold, tracks))

    cm, _ = waiting_manager()
    cm.register(Tracking(1))

    cm.flush_media(hold=True, tracks=frozenset({"main_audio"}))

    assert flushed == [(True, frozenset({"main_audio"}))]


@pytest.mark.parametrize("hold", [False, True])
def test_a_connection_without_the_tracks_argument_flushes_every_track(hold: bool) -> None:
    # A flushed track must not play past the cut, so the whole queue goes; the
    # picture is kept either way, as a flush of some tracks sends no black.
    flushed: list[bool] = []

    class Unaware(FakeConnection):
        """A transport written before the flush of some tracks."""

        def flush_media(self, *, hold: bool = False) -> None:  # type: ignore[ty:invalid-method-override]  # the old shape under test
            flushed.append(hold)

    cm, _ = waiting_manager()
    cm.register(cast(Connection, Unaware(1)))

    cm.flush_media(hold=hold, tracks=frozenset({"main_audio"}))

    assert flushed == [True]


def test_a_trimmed_chunk_reaches_the_connections_and_none_stops_the_fan_out() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    trimmed = MediaChunk(bundle=MediaBundle(), fps=24.0, n_frames=1)
    answers: list[MediaChunk | None] = [trimmed, None]

    cm.broadcast_media(
        MediaChunk(bundle=MediaBundle(), fps=30.0, n_frames=1), trim=lambda c: answers.pop(0)
    )

    assert a.media == [trimmed]
    assert b.media == []


def test_set_media_rate_reaches_every_connection() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.set_media_rate(24.0)
    assert (a.media_rate, b.media_rate) == (24.0, 24.0)


def test_set_media_depth_reaches_every_connection() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.set_media_depth(8)
    assert (a.media_depth, b.media_depth) == (8, 8)


FanOut = Callable[[ConnectionManager], object]


def _refuse_to_encode_frame(_version: ProtocolVersion) -> bytes:
    """Stand in for a codec handed a payload it cannot render."""
    raise TypeError("value is not serialisable")


def _refuse_to_encode_response(_version: ProtocolVersion) -> tuple[Channel, bytes]:
    """The channel-picking form of :func:`_refuse_to_encode_frame`."""
    raise TypeError("value is not serialisable")


# Every fan-out that walks the whole registry, each invoked the way its caller
# does. A client dropping mid-fan-out has to be survivable on all of them, not
# only on the media path where it was first seen.
_FAN_OUTS: list[tuple[str, FanOut]] = [
    ("broadcast", lambda cm: cm.broadcast(lambda _version: b"frame")),
    (
        "broadcast_response",
        lambda cm: cm.broadcast_response(lambda _version: (Channel.DATA, b"frame")),
    ),
    (
        "broadcast_media",
        lambda cm: cm.broadcast_media(MediaChunk(bundle=MediaBundle(), fps=30.0, n_frames=1)),
    ),
    ("flush_media", lambda cm: cm.flush_media()),
    ("set_media_rate", lambda cm: cm.set_media_rate(24.0)),
    ("set_media_depth", lambda cm: cm.set_media_depth(8)),
]


@pytest.mark.parametrize(("name", "fan_out"), _FAN_OUTS, ids=[name for name, _ in _FAN_OUTS])
def test_fan_out_survives_a_drop_landing_inside_it(name: str, fan_out: FanOut) -> None:
    """A client leaving mid-fan-out must not break the fan-out.

    Dropping the second connection from inside the first one's outbound call is
    the deterministic form of the real race, where the drop arrives on the event
    loop while the model's thread is part-way through the registry.
    """
    cm, _ = waiting_manager()
    leaving = FakeConnection(2)
    staying = FakeConnection(1, on_outbound=lambda: cm.drop(leaving.id))
    cm.register(staying)
    cm.register(leaving)

    fan_out(cm)

    assert cm.count == 1


def test_fan_out_reaches_the_rest_when_one_connection_raises() -> None:
    """One failing wire is the fan-out's to absorb, not the session's to die on.

    The fan-out runs on the model's own thread, so an exception let through here
    would surface as a crash of the model's run loop and end the session for
    every client on it.
    """
    cm, _ = waiting_manager()

    def fail() -> None:
        raise RuntimeError("wire is gone")

    broken = FakeConnection(1, on_outbound=fail)
    healthy = FakeConnection(2)
    cm.register(broken)
    cm.register(healthy)
    chunk = MediaChunk(bundle=MediaBundle(), fps=30.0, n_frames=1)

    cm.broadcast_media(chunk)

    assert healthy.media == [chunk]


def test_an_absorbed_failure_names_the_wire_it_came_from(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An absorbed failure has to identify its connection to be actionable.

    Every client in a session logs through the same fan-out, so the operation
    alone cannot tell an operator which wire is the one failing.
    """
    cm, _ = waiting_manager()

    def fail() -> None:
        raise RuntimeError("wire is gone")

    cm.register(FakeConnection(1, on_outbound=fail))
    chunk = MediaChunk(bundle=MediaBundle(), fps=30.0, n_frames=1)

    with caplog.at_level(logging.ERROR, logger="reactor_runtime.runner.connection_manager"):
        cm.broadcast_media(chunk)

    assert len(caplog.records) == 1
    fields = getattr(caplog.records[0], "reactor_fields", {})
    assert fields["conn_id"] == ConnId(1)
    assert fields["operation"] == "broadcast_media"


_ENCODING_FAN_OUTS: list[tuple[str, FanOut]] = [
    ("broadcast", lambda cm: cm.broadcast(_refuse_to_encode_frame)),
    ("broadcast_response", lambda cm: cm.broadcast_response(_refuse_to_encode_response)),
]


@pytest.mark.parametrize(
    ("name", "fan_out"), _ENCODING_FAN_OUTS, ids=[name for name, _ in _ENCODING_FAN_OUTS]
)
def test_an_encode_failure_propagates_out_of_the_fan_out(name: str, fan_out: FanOut) -> None:
    """Encoding is not one client's to fail, so its failure is not absorbed.

    A payload the codec cannot render fails identically for every connection, so
    absorbing it would report an authoring mistake as N wire failures and let the
    message reach nobody. It belongs to the caller that built the payload.
    """
    cm, _ = waiting_manager()
    cm.register(FakeConnection(1))
    cm.register(FakeConnection(2))

    with pytest.raises(TypeError, match="not serialisable"):
        fan_out(cm)


def test_media_fan_out_is_safe_against_concurrent_connection_churn() -> None:
    """The reported shape: one thread fanning out while another registers and drops.

    Reads come off the model's thread and its emit worker while writes come off
    the runtime's event loop, so the two genuinely run at once in production. The
    residents widen each pass over the registry and the short switch interval
    lands the writer inside one, which is what makes the race reproducible here
    rather than merely possible.
    """
    cm, _ = waiting_manager()
    for cid in range(1, 64):
        cm.register(SilentConnection(cid))
    chunk = MediaChunk(bundle=MediaBundle(), fps=30.0, n_frames=1)
    failures: list[Exception] = []
    stop = threading.Event()

    def fan_out_until_stopped() -> None:
        # Held rather than swallowed: the main thread re-raises it below, so a
        # failure keeps the traceback that a thread would otherwise only print.
        try:
            while not stop.is_set():
                cm.broadcast_media(chunk)
        except Exception as error:
            failures.append(error)

    thread = threading.Thread(target=fan_out_until_stopped, name="fan-out")
    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    thread.start()
    try:
        for cid in range(1000, 3000):
            cm.register(SilentConnection(cid))
            cm.drop(ConnId(cid))
    finally:
        stop.set()
        thread.join(timeout=10.0)
        sys.setswitchinterval(previous_interval)

    assert not thread.is_alive()
    if failures:
        raise failures[0]


def test_first_publisher_wins_and_resumes_the_track() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    assert cm.publish_track(ConnId(1), "camera") is True
    assert a.resumed == ["camera"]
    assert cm.publish_track(ConnId(2), "camera") is False
    assert b.resumed == []


def test_publish_from_unregistered_connection_is_refused() -> None:
    cm, _ = waiting_manager()
    assert cm.publish_track(ConnId(7), "camera") is False


def test_unpublish_releases_the_slot_and_pauses_the_holder() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.publish_track(ConnId(1), "camera")
    cm.unpublish_track(ConnId(1), "camera")
    assert a.paused == ["camera"]
    assert cm.publish_track(ConnId(2), "camera") is True
    assert b.resumed == ["camera"]


def test_non_owner_cannot_release_a_track() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.publish_track(ConnId(1), "camera")
    cm.unpublish_track(ConnId(2), "camera")
    assert a.paused == []
    assert cm.publish_track(ConnId(2), "camera") is False


def test_drop_releases_held_tracks() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.publish_track(ConnId(1), "camera")
    cm.drop(ConnId(1))
    assert cm.publish_track(ConnId(2), "camera") is True


class WatchingConnection(FakeConnection):
    """A connection that records each input track it is told is free."""

    def __init__(self, cid: int, *, fail: bool = False) -> None:
        super().__init__(cid)
        self.freed: list[str] = []
        self._fail = fail

    def input_track_freed(self, name: str) -> None:
        if self._fail:
            raise RuntimeError("watcher broke")
        self.freed.append(name)


def test_a_watcher_is_told_when_the_holder_unpublishes_an_input() -> None:
    cm, _ = waiting_manager()
    holder, watcher = FakeConnection(1), WatchingConnection(2)
    cm.register(holder)
    cm.register(watcher)
    cm.publish_track(ConnId(1), "camera")

    cm.unpublish_track(ConnId(2), "camera")  # not the holder: nothing is freed
    assert watcher.freed == []
    cm.unpublish_track(ConnId(1), "camera")

    assert watcher.freed == ["camera"]


def test_a_watcher_is_told_of_each_input_a_closed_holder_held() -> None:
    cm, _ = waiting_manager()
    holder, broken, watcher = (
        FakeConnection(1),
        WatchingConnection(2, fail=True),
        WatchingConnection(3),
    )
    for conn in (holder, broken, watcher):
        cm.register(conn)
    cm.publish_track(ConnId(1), "camera")
    cm.publish_track(ConnId(1), "mic")

    cm.drop(ConnId(1))

    # A watcher that raises does not keep the others from hearing it.
    assert watcher.freed == ["camera", "mic"]


def test_a_reconnect_releases_the_tracks_so_the_new_handle_can_publish_them() -> None:
    cm, _ = waiting_manager()
    first = FakeConnection(1)
    cm.register(first)
    assert cm.publish_track(ConnId(1), "webcam") is True

    replacement = FakeConnection(1)
    cm.register(replacement)

    assert cm.publish_track(ConnId(1), "webcam") is True
    assert replacement.resumed == ["webcam"]
    assert first.paused == []


def test_a_reconnect_tells_each_watcher_of_each_track_it_released() -> None:
    cm, _ = waiting_manager()
    watcher = WatchingConnection(2)
    cm.register(FakeConnection(1))
    cm.register(watcher)
    cm.publish_track(ConnId(1), "webcam")
    cm.publish_track(ConnId(1), "mic")

    cm.register(FakeConnection(1))

    assert watcher.freed == ["webcam", "mic"]


def test_a_reconnecting_watcher_is_not_told_of_the_tracks_its_own_id_released() -> None:
    cm, _ = waiting_manager()
    first = WatchingConnection(1)
    cm.register(first)
    cm.publish_track(ConnId(1), "webcam")

    replacement = WatchingConnection(1)
    cm.register(replacement)

    assert first.freed == []
    assert replacement.freed == []


def test_a_reconnect_keeps_the_tracks_other_connections_hold() -> None:
    cm, _ = waiting_manager()
    watcher = WatchingConnection(3)
    for conn in (FakeConnection(1), FakeConnection(2), watcher):
        cm.register(conn)
    cm.publish_track(ConnId(1), "webcam")
    cm.publish_track(ConnId(2), "mic")

    cm.register(FakeConnection(1))

    assert watcher.freed == ["webcam"]
    assert cm.publish_track(ConnId(1), "mic") is False
    assert cm.publish_track(ConnId(3), "mic") is False


def test_a_reconnect_that_releases_tracks_does_not_re_drive_the_session() -> None:
    cm, sm = waiting_manager()
    cm.register(FakeConnection(1))
    cm.publish_track(ConnId(1), "webcam")
    seen: list[Transition] = []
    sm.on_transition(seen.append)

    cm.register(FakeConnection(1))

    assert seen == []
    expect_state(sm, SessionState.STREAMING)


def test_registering_the_same_handle_again_keeps_its_tracks() -> None:
    cm, _ = waiting_manager()
    conn, watcher = FakeConnection(1), WatchingConnection(2)
    cm.register(conn)
    cm.register(watcher)
    cm.publish_track(ConnId(1), "webcam")

    cm.register(conn)

    assert watcher.freed == []
    assert cm.publish_track(ConnId(2), "webcam") is False


def test_keepalive_does_not_advance_the_session() -> None:
    cm, sm = waiting_manager()
    cm.register(FakeConnection(1))
    seen: list[Transition] = []
    sm.on_transition(seen.append)
    cm.note_keepalive(ConnId(1))
    cm.note_keepalive(ConnId(404))
    assert seen == []
    assert sm.current_state is SessionState.STREAMING


@pytest.mark.asyncio
async def test_close_is_awaitable_on_the_fake() -> None:
    conn = FakeConnection(1)
    await conn.close()
    assert conn.closed is True


@pytest.mark.asyncio
async def test_close_all_closes_every_connection_and_empties_the_registry() -> None:
    cm, _ = waiting_manager()
    a, b = FakeConnection(1), FakeConnection(2)
    cm.register(a)
    cm.register(b)
    cm.publish_track(ConnId(1), "camera")
    await cm.close_all()
    assert a.closed is True
    assert b.closed is True
    assert cm.count == 0
    assert cm.publish_track(ConnId(1), "camera") is False


@pytest.mark.asyncio
async def test_close_all_does_not_drive_the_session_machine() -> None:
    cm, sm = waiting_manager()
    cm.register(FakeConnection(1))
    seen: list[Transition] = []
    sm.on_transition(seen.append)
    await cm.close_all()
    assert seen == []
    assert sm.current_state is SessionState.STREAMING


class MessageTimedConnection(MeasuredConnection):
    """A fake whose transport also times its data-channel messages."""

    def __init__(self, cid: int, reading: TransportReading | None) -> None:
        super().__init__(cid, reading)
        self.stages: tuple[MessageStage, ...] = (
            MessageStage("queue_wait", total_ms=0.3, messages=3),
            MessageStage("reassembly", total_ms=6.0, messages=3),
        )

    def take_message_stages(self) -> tuple[MessageStage, ...]:
        taken, self.stages = self.stages, ()
        return taken


def test_a_connections_message_stages_are_taken_once_onto_its_reading() -> None:
    cm, _ = waiting_manager()
    reading = TransportReading(metrics={"connection_rtt_ms": 1.0})
    conn = MessageTimedConnection(2, reading)
    stages = conn.stages
    cm.register(conn)

    [(_, first)] = cm.take_stages()
    [(_, second)] = cm.take_stages()

    assert first.message_stages == stages
    # The window started again with the first report.
    assert second == reading


def test_a_connection_without_a_reading_keeps_its_message_stages() -> None:
    cm, _ = waiting_manager()
    conn = MessageTimedConnection(2, None)
    cm.register(conn)

    assert cm.take_stages() == []
    assert conn.stages != ()


class FullyTimedConnection(MessageTimedConnection):
    """A fake whose transport times both its frames and its messages."""

    def __init__(self, cid: int, reading: TransportReading) -> None:
        super().__init__(cid, reading)
        self.frame_stages: dict[str, tuple[FrameStage, ...]] = {
            "main_video": (FrameStage("delivery", total_ms=8.0, frames=10),)
        }

    def take_frame_stages(self, tracks: Collection[str]) -> dict[str, tuple[FrameStage, ...]]:
        taken, self.frame_stages = self.frame_stages, {}
        return taken


def test_one_take_adds_a_connections_frame_and_message_stages() -> None:
    cm, _ = waiting_manager()
    video = TransportTrackReading("main_video", TrackKind.VIDEO, ClientTrackDirection.RECVONLY)
    conn = FullyTimedConnection(2, TransportReading(tracks=(video,)))
    frames, messages = conn.frame_stages["main_video"], conn.stages
    cm.register(conn)

    [(_, reading)] = cm.take_stages()

    assert reading.tracks[0].frame_stages == frames
    assert reading.message_stages == messages


def test_broadcast_media_names_the_video_connections_it_reached() -> None:
    cm, _ = waiting_manager()
    video = FakeConnection(1, capabilities=ConnectionCapabilities(carries_video=True))
    audio_only = FakeConnection(
        2, capabilities=ConnectionCapabilities(carries_video=False, carries_audio=True)
    )
    data_only = FakeConnection(
        3, capabilities=ConnectionCapabilities(carries_video=False, carries_audio=False)
    )
    for conn in (video, audio_only, data_only):
        cm.register(conn)

    sent = cm.broadcast_media(MediaChunk(bundle=MediaBundle(), fps=30.0, n_frames=1))

    assert sent == [ConnId(1)]


class RefusingConnection(FakeConnection):
    """A connection whose wire rejects every media chunk."""

    def send_media(self, chunk: MediaChunk) -> None:
        raise RuntimeError("wire closed")


def test_broadcast_media_leaves_out_a_connection_that_rejected_the_chunk() -> None:
    cm, _ = waiting_manager()
    cm.register(RefusingConnection(1, capabilities=ConnectionCapabilities(carries_video=True)))
    cm.register(FakeConnection(2, capabilities=ConnectionCapabilities(carries_video=True)))

    sent = cm.broadcast_media(MediaChunk(bundle=MediaBundle(), fps=30.0, n_frames=1))

    assert sent == [ConnId(2)]


def test_claim_conn_id_says_whether_the_claim_is_new() -> None:
    cm, _ = waiting_manager()

    assert cm.claim_conn_id(ConnId(5001), "webrtc") is True
    assert cm.claim_conn_id(ConnId(5001), "webrtc") is False


def test_release_conn_id_frees_only_the_releasing_transports_claim() -> None:
    cm, _ = waiting_manager()
    cm.claim_conn_id(ConnId(5001), "webrtc")
    cm.claim_conn_id(ConnId(5002), "room")

    cm.release_conn_id(ConnId(5001), "webrtc")
    cm.release_conn_id(ConnId(5002), "webrtc")

    assert cm.claim_conn_id(ConnId(5001), "room") is True
    with pytest.raises(ConnectionIdClaimedError):
        cm.claim_conn_id(ConnId(5002), "webrtc")


@pytest.mark.asyncio
async def test_the_system_clients_id_is_held_by_the_runtime_in_every_session() -> None:
    cm, _ = waiting_manager()
    with pytest.raises(ConnectionIdClaimedError):
        cm.claim_conn_id(ConnId(0), "webrtc")

    await cm.close_all()

    with pytest.raises(ConnectionIdClaimedError):
        cm.claim_conn_id(ConnId(0), "webrtc")


def test_no_transport_name_can_claim_or_release_the_system_clients_id() -> None:
    cm, _ = waiting_manager()

    cm.release_conn_id(ConnId(0), "runtime")

    with pytest.raises(ConnectionIdClaimedError):
        cm.claim_conn_id(ConnId(0), "runtime")


def test_a_step_reply_rides_the_data_channel_whatever_channel_the_codec_names() -> None:
    manager, _ = waiting_manager()
    conn = FakeConnection(1, protocol_version=ProtocolVersion.V1)
    manager.register(conn)

    manager.send_step_reply(conn.id, lambda version: (Channel.CONTROL, b"reply"))

    assert conn.messages == [b"reply"]
    assert conn.control == []


def _too_large(size: int) -> bytes:
    return f"too large: {size}".encode()


async def test_a_step_result_that_fits_goes_out_whole() -> None:
    manager, _ = waiting_manager()
    conn = FakeConnection(1, protocol_version=ProtocolVersion.V1)
    conn.max_message_size = 6
    manager.register(conn)

    await manager.send_step_result(conn.id, b"result", _too_large)

    assert conn.messages == [b"result"]


async def test_a_step_result_over_the_connections_limit_is_replaced_by_its_too_large_answer() -> (
    None
):
    manager, _ = waiting_manager()
    conn = FakeConnection(1, protocol_version=ProtocolVersion.V1)
    conn.max_message_size = 5
    manager.register(conn)

    await manager.send_step_result(conn.id, b"result", _too_large)

    assert conn.messages == [b"too large: 6"]


class EngineRefusingConnection(FakeConnection):
    """A connection whose media engine refuses its first step result as too large."""

    def __init__(self, cid: int) -> None:
        super().__init__(cid, protocol_version=ProtocolVersion.V1)
        self.refusals = 1

    async def send_step_result(self, payload: bytes) -> bool:
        if self.refusals:
            self.refusals -= 1
            return False
        return await super().send_step_result(payload)


async def test_a_step_result_the_engine_refuses_is_answered_as_too_large() -> None:
    manager, _ = waiting_manager()
    conn = EngineRefusingConnection(1)
    manager.register(conn)

    await manager.send_step_result(conn.id, b"result", _too_large)

    assert conn.messages == [b"too large: 6"]


def test_message_chunking_reads_the_connection_and_is_false_for_an_unknown_one() -> None:
    manager, _ = waiting_manager()
    conn = FakeConnection(1, protocol_version=ProtocolVersion.V1)
    conn.message_chunking = False
    manager.register(conn)
    chunked = FakeConnection(2, protocol_version=ProtocolVersion.V1)
    manager.register(chunked)

    assert manager.message_chunking(conn.id) is False
    assert manager.message_chunking(chunked.id) is True
    assert manager.message_chunking(ConnId(3)) is False
