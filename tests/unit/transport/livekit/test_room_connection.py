import asyncio
import gc
import logging
import time
from typing import Any, cast

import numpy as np
import pytest
from livekit import rtc

from reactor_runtime.core import (
    Connection,
    ConnectionOrigin,
    ConnectionOriginSource,
    ConnId,
    InputTrackWatcher,
    MediaBundle,
    MediaChunk,
    TrackData,
    TrackDirection,
    TrackInfo,
    TrackKind,
)
from reactor_runtime.transport.livekit.connection import VIDEO_SOURCE_SIZE, RoomConnection

VIDEO = TrackInfo(name="main_video", kind=TrackKind.VIDEO, direction=TrackDirection.OUT)
AUDIO = TrackInfo(
    name="main_audio", kind=TrackKind.AUDIO, rate=24_000, direction=TrackDirection.OUT
)


class FakeVideoSource:
    def __init__(self, width: int, height: int) -> None:
        self.size = (width, height)
        self.frames: list[rtc.VideoFrame] = []

    def capture_frame(self, frame: rtc.VideoFrame) -> None:
        self.frames.append(frame)


class Videos:
    """Makes the connection's video sources, and records each track it publishes."""

    def __init__(self) -> None:
        self.made: list[FakeVideoSource] = []
        self.published: list[tuple[str, FakeVideoSource, int]] = []

    def source(self, width: int, height: int) -> rtc.VideoSource:
        made = FakeVideoSource(width, height)
        self.made.append(made)
        return cast(Any, made)

    async def publish(self, name: str, source: rtc.VideoSource) -> None:
        held = cast(FakeVideoSource, source)
        # How many frames the source had been given when the track was published.
        self.published.append((name, held, len(held.frames)))

    @property
    def frames(self) -> list[rtc.VideoFrame]:
        return [frame for made in self.made for frame in made.frames]


class FakeAudioSource:
    def __init__(self) -> None:
        self.frames: list[rtc.AudioFrame] = []
        self.cleared = 0

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        self.frames.append(frame)

    def clear_queue(self) -> None:
        self.cleared += 1


class Leaves:
    """Records each time the connection leaves its room."""

    def __init__(self) -> None:
        self.count = 0

    async def __call__(self) -> None:
        self.count += 1


def make_connection(
    leaves: Leaves | None = None,
) -> tuple[RoomConnection, Videos, FakeAudioSource]:
    videos, audio = Videos(), FakeAudioSource()
    conn = RoomConnection(
        ConnId(4711),
        asyncio.get_running_loop(),
        {"main_audio": cast(Any, audio)},
        {"main_video": VIDEO, "main_audio": AUDIO},
        on_close=leaves or Leaves(),
        publish_video=videos.publish,
        video_source=videos.source,
    )
    return conn, videos, audio


def bundle(value: int) -> MediaBundle:
    return MediaBundle(
        tracks={
            "main_video": TrackData(info=VIDEO, data=np.full((2, 3, 3), value, np.uint8)),
            "main_audio": TrackData(
                info=AUDIO, data=np.arange(960, dtype=np.int16).reshape(1, -1) + value
            ),
        }
    )


async def _settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def test_the_room_connection_is_a_system_connection_that_carries_media() -> None:
    conn, _, _ = make_connection()

    assert isinstance(conn, Connection)
    assert conn.id == 4711
    assert isinstance(conn, ConnectionOriginSource)
    assert conn.origin == ConnectionOrigin(transport="livekit", system=True)
    assert conn.capabilities.carries_video
    assert conn.capabilities.carries_audio
    assert conn.message_chunking is False


async def test_the_room_connection_hands_on_each_freed_input_until_it_closes() -> None:
    freed: list[str] = []
    videos, audio = Videos(), FakeAudioSource()
    conn = RoomConnection(
        ConnId(4711),
        asyncio.get_running_loop(),
        {"main_audio": cast(Any, audio)},
        {"main_video": VIDEO, "main_audio": AUDIO},
        on_close=Leaves(),
        on_input_freed=freed.append,
        publish_video=videos.publish,
        video_source=videos.source,
    )
    assert isinstance(conn, InputTrackWatcher)
    conn.start()

    conn.input_track_freed("camera")
    await conn.close()
    conn.input_track_freed("mic")

    assert freed == ["camera"]


async def test_closing_the_room_connection_leaves_the_room_once() -> None:
    leaves = Leaves()
    conn, _, _ = make_connection(leaves)
    conn.start()

    await conn.close()
    await conn.close()

    assert leaves.count == 1


async def test_a_paced_frame_reaches_its_video_and_audio_sources_unchanged() -> None:
    conn, video, audio = make_connection()
    conn.start()

    conn._send_frame(bundle(5))
    await _settle()

    (frame,) = video.frames
    assert (frame.width, frame.height, frame.type) == (3, 2, rtc.VideoBufferType.RGB24)
    assert bytes(frame.data) == np.full((2, 3, 3), 5, np.uint8).tobytes()
    (sound,) = audio.frames
    assert (sound.sample_rate, sound.num_channels, sound.samples_per_channel) == (24_000, 1, 960)
    assert bytes(sound.data) == (np.arange(960, dtype=np.int16) + 5).tobytes()
    await conn.close()


async def test_audio_reaches_the_source_in_the_order_it_was_paced() -> None:
    conn, _, audio = make_connection()
    conn.start()

    for value in range(10):
        conn._send_frame(bundle(value))
    await _settle()

    firsts = [np.frombuffer(bytes(f.data), np.int16)[0] for f in audio.frames]
    assert firsts == list(range(10))
    await conn.close()


async def test_a_flush_clears_the_audio_waiting_for_the_room() -> None:
    conn, _, audio = make_connection()
    # No pump running: the frames wait, as they would for a room that is behind.
    for value in range(3):
        conn._send_frame(bundle(value))
    await _settle()

    conn.flush_media(hold=True)
    await _settle()

    assert conn._audio["main_audio"].pending.empty()
    assert audio.cleared == 1
    await conn.close()


async def test_a_flush_of_another_track_leaves_the_audio_waiting_for_the_room() -> None:
    conn, _, audio = make_connection()
    for value in range(3):
        conn._send_frame(bundle(value))
    await _settle()

    conn.flush_media(hold=True, tracks=frozenset({"main_video"}))
    await _settle()

    assert conn._audio["main_audio"].pending.qsize() == 3
    assert audio.cleared == 0

    conn.flush_media(hold=True, tracks=frozenset({"main_audio"}))
    await _settle()

    assert conn._audio["main_audio"].pending.empty()
    assert audio.cleared == 1
    await conn.close()


async def test_closing_drops_the_audio_waiting_for_the_room() -> None:
    conn, _, audio = make_connection()
    # No pump running: the frames wait, as they would for a room that is behind.
    for value in range(3):
        conn._send_frame(bundle(value))
    await _settle()

    await conn.close()

    assert audio.cleared == 1


class RefusingAudioSource(FakeAudioSource):
    def clear_queue(self) -> None:
        raise AssertionError("the native source is gone")


async def test_closing_leaves_the_room_even_when_the_audio_cannot_be_cleared() -> None:
    leaves = Leaves()
    conn = RoomConnection(
        ConnId(4711),
        asyncio.get_running_loop(),
        {"main_audio": cast(Any, RefusingAudioSource())},
        {"main_video": VIDEO, "main_audio": AUDIO},
        on_close=leaves,
        publish_video=Videos().publish,
        video_source=Videos().source,
    )
    conn.start()

    await conn.close()

    assert leaves.count == 1


async def test_closing_clears_every_audio_track_when_one_cannot_be_cleared() -> None:
    refusing, kept = RefusingAudioSource(), FakeAudioSource()
    second = TrackInfo(
        name="second_audio", kind=TrackKind.AUDIO, rate=24_000, direction=TrackDirection.OUT
    )
    conn = RoomConnection(
        ConnId(4711),
        asyncio.get_running_loop(),
        {"main_audio": cast(Any, refusing), "second_audio": cast(Any, kept)},
        {"main_video": VIDEO, "main_audio": AUDIO, "second_audio": second},
        on_close=Leaves(),
        publish_video=Videos().publish,
        video_source=Videos().source,
    )
    # No pump running: the frames wait, as they would for a room that is behind.
    conn._send_frame(bundle(1))
    await _settle()

    await conn.close()

    assert kept.cleared == 1
    assert all(out.pending.empty() for out in conn._audio.values())


class StalledAudioSource(FakeAudioSource):
    """An audio source whose capture waits, as one whose own queue is full does."""

    def __init__(self) -> None:
        super().__init__()
        self.capturing = asyncio.Event()
        self.cancelled = False

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        self.capturing.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled = True
            raise


async def test_closing_while_a_frame_is_being_captured_cancels_it_and_leaves() -> None:
    leaves, audio = Leaves(), StalledAudioSource()
    conn = RoomConnection(
        ConnId(4711),
        asyncio.get_running_loop(),
        {"main_audio": cast(Any, audio)},
        {"main_video": VIDEO, "main_audio": AUDIO},
        on_close=leaves,
        publish_video=Videos().publish,
        video_source=Videos().source,
    )
    conn.start()
    for value in range(3):
        conn._send_frame(bundle(value))
    await asyncio.wait_for(audio.capturing.wait(), timeout=1.0)

    await conn.close()
    await _settle()

    assert audio.cancelled
    assert audio.cleared == 1
    assert leaves.count == 1


async def test_messages_to_the_system_client_are_dropped() -> None:
    conn, video, audio = make_connection()

    conn.send_message(b"frame")
    conn.send_control(b"frame")

    assert video.frames == []
    assert audio.frames == []


async def test_media_sent_through_the_connection_is_paced_into_the_room() -> None:
    conn, video, _ = make_connection()
    conn.start()
    data = np.stack([np.full((2, 3, 3), v, np.uint8) for v in (1, 2)])
    chunk = MediaChunk(
        bundle=MediaBundle(tracks={"main_video": TrackData(info=VIDEO, data=data)}),
        fps=100.0,
        n_frames=2,
    )

    conn.send_media(chunk)
    await asyncio.sleep(0.1)

    assert [bytes(f.data)[0] for f in video.frames] == [1, 2]
    await conn.close()


async def test_closing_leaves_the_room_even_when_the_pacer_does_not_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leaves = Leaves()
    conn, _, _ = make_connection(leaves)
    conn.start()
    real_stop = conn._pacer.stop

    def stuck() -> None:
        raise RuntimeError("the pacer thread did not stop")

    monkeypatch.setattr(conn._pacer, "stop", stuck)

    try:
        await conn.close()
        await _settle()

        assert leaves.count == 1
        assert all(out.pump is not None and out.pump.done() for out in conn._audio.values())
    finally:
        await asyncio.to_thread(real_stop)


async def test_the_audio_pump_drops_a_refused_frame_and_keeps_feeding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn, _, audio = make_connection()
    refused = {1}
    capture = audio.capture_frame

    async def flaky(frame: rtc.AudioFrame) -> None:
        if np.frombuffer(bytes(frame.data), np.int16)[0] in refused:
            raise RuntimeError("the source refused the frame")
        await capture(frame)

    monkeypatch.setattr(audio, "capture_frame", flaky)
    conn.start()

    for value in range(4):
        conn._send_frame(bundle(value))
    await _settle()

    firsts = [np.frombuffer(bytes(f.data), np.int16)[0] for f in audio.frames]
    assert firsts == [0, 2, 3]
    await conn.close()


async def test_a_video_track_is_published_on_its_first_frame_once_its_source_has_it() -> None:
    conn, videos, _ = make_connection()
    conn.start()
    try:
        await _settle()
        assert videos.published == []

        conn._send_frame(bundle(7))
        await _settle()

        ((name, source, given),) = videos.published
        assert name == "main_video"
        # The frame went in before the publish, so the source sends no black placeholder.
        assert given == 1
        # The size the encodings are picked from, whatever the model's frame size.
        assert source.size == VIDEO_SOURCE_SIZE
    finally:
        await conn.close()


class SlowFirstCapture(FakeVideoSource):
    """A source whose first capture takes a while, as a native call on a busy host can."""

    def capture_frame(self, frame: rtc.VideoFrame) -> None:
        if not self.frames:
            time.sleep(0.05)
        super().capture_frame(frame)


async def test_the_first_frame_is_captured_before_the_publish_starts_from_the_pacer_thread() -> (
    None
):
    videos = Videos()

    def slow_source(width: int, height: int) -> rtc.VideoSource:
        made = SlowFirstCapture(width, height)
        videos.made.append(made)
        return cast(Any, made)

    conn = RoomConnection(
        ConnId(4711),
        asyncio.get_running_loop(),
        {"main_audio": cast(Any, FakeAudioSource())},
        {"main_video": VIDEO, "main_audio": AUDIO},
        on_close=Leaves(),
        publish_video=videos.publish,
        video_source=slow_source,
    )
    conn.start()
    try:
        # From another thread, as the pacer sends frames: the loop is free to run
        # the publish meanwhile, so it must not be handed over before the capture.
        await asyncio.to_thread(conn._send_frame, bundle(7))
        await _settle()

        ((_, _, given),) = videos.published
        assert given == 1
    finally:
        await conn.close()


class FailingFirstCapture(FakeVideoSource):
    """A source whose first capture fails, as a native call can."""

    failed = False

    def capture_frame(self, frame: rtc.VideoFrame) -> None:
        if not FailingFirstCapture.failed:
            FailingFirstCapture.failed = True
            raise RuntimeError("the native source refused the frame")
        super().capture_frame(frame)


async def test_a_first_capture_that_fails_leaves_the_track_to_publish_on_the_next_frame() -> None:
    videos = Videos()
    FailingFirstCapture.failed = False

    def failing_source(width: int, height: int) -> rtc.VideoSource:
        made = FailingFirstCapture(width, height)
        videos.made.append(made)
        return cast(Any, made)

    conn = RoomConnection(
        ConnId(4711),
        asyncio.get_running_loop(),
        {},
        {"main_video": VIDEO},
        on_close=Leaves(),
        publish_video=videos.publish,
        video_source=failing_source,
    )
    conn.start()
    try:
        with pytest.raises(RuntimeError):
            conn._send_frame(bundle(1))
        conn._send_frame(bundle(2))
        await _settle()

        ((_, source, given),) = videos.published
        assert given == 1
        assert bytes(source.frames[0].data)[0] == 2
    finally:
        await conn.close()


async def test_each_video_track_is_published_on_its_own_first_frame() -> None:
    second = TrackInfo(name="second_video", kind=TrackKind.VIDEO, direction=TrackDirection.OUT)
    videos = Videos()
    conn = RoomConnection(
        ConnId(4711),
        asyncio.get_running_loop(),
        {},
        {"main_video": VIDEO, "second_video": second},
        on_close=Leaves(),
        publish_video=videos.publish,
        video_source=videos.source,
    )
    conn.start()
    try:
        main = TrackData(info=VIDEO, data=np.full((2, 3, 3), 1, np.uint8))
        conn._send_frame(MediaBundle(tracks={"main_video": main}))
        await _settle()
        assert [name for name, _, _ in videos.published] == ["main_video"]

        side = TrackData(info=second, data=np.full((2, 3, 3), 2, np.uint8))
        conn._send_frame(MediaBundle(tracks={"main_video": main, "second_video": side}))
        await _settle()

        assert [name for name, _, _ in videos.published] == ["main_video", "second_video"]
        assert len(videos.made) == 2
    finally:
        await conn.close()


async def test_a_video_publish_that_raises_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    videos = Videos()

    async def refuse(name: str, source: rtc.VideoSource) -> None:
        raise RuntimeError("no track")

    conn = RoomConnection(
        ConnId(4711),
        asyncio.get_running_loop(),
        {},
        {"main_video": VIDEO},
        on_close=Leaves(),
        publish_video=refuse,
        video_source=videos.source,
    )
    lost: list[dict[str, Any]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: lost.append(context))
    conn.start()
    try:
        with caplog.at_level(logging.ERROR):
            conn._send_frame(bundle(1))
            await _settle()

        assert any("publishing a video track failed" in r.getMessage() for r in caplog.records)
        gc.collect()
        assert lost == []
    finally:
        await conn.close()


async def test_a_video_track_is_published_once_and_keeps_its_source() -> None:
    conn, videos, _ = make_connection()
    conn.start()
    try:
        for value in range(4):
            conn._send_frame(bundle(value))
        await _settle()

        assert len(videos.made) == 1
        assert len(videos.published) == 1
        assert [bytes(f.data)[0] for f in videos.made[0].frames] == [0, 1, 2, 3]
    finally:
        await conn.close()


async def test_a_closed_connection_publishes_no_video_track() -> None:
    conn, videos, _ = make_connection()
    conn.start()
    conn._send_frame(bundle(1))
    # The publish is handed to the loop; the connection closes before it runs.
    await conn.close()
    await _settle()

    assert videos.published == []


async def test_a_publish_queued_before_the_close_and_run_after_it_publishes_nothing() -> None:
    conn, videos, _ = make_connection()
    conn.start()
    conn._send_frame(bundle(1))
    await asyncio.sleep(0)  # the publish task is made, not yet run

    # The close begins before the task runs, and waits on the pacer meanwhile.
    await conn.close()
    await _settle()

    assert conn.closed
    assert videos.published == []


async def test_a_frame_paced_after_the_close_makes_no_video_source() -> None:
    conn, videos, _ = make_connection()
    conn.start()
    await conn.close()

    conn._send_frame(bundle(1))
    await _settle()

    assert videos.made == []
    assert videos.published == []
