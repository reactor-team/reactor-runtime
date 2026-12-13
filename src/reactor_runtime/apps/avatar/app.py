"""ReactorAvatarApp: a talking avatar that lip-syncs to streamed speech.

A model subclasses :class:`ReactorAvatarApp`, declares its pacing, and writes
``load()`` and ``generate()``. The class runs everything else: the replies
arriving on ``agent_audio``, what each call renders, the render thread, pairing
frames with their speech, the playout clock, interrupts, the playback reports,
the portrait, the controls, stepped sessions, and the split with a model
server.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, cast

from reactor_runtime.apps.avatar.contract import (
    INTERRUPTED_FRAMES,
    SPEECH_RATE,
    AvatarControls,
    AvatarInput,
    AvatarInterrupt,
    AvatarOutput,
    AvatarSpeech,
    AvatarState,
    InterruptedFrames,
)
from reactor_runtime.apps.avatar.loop import _AvatarLoop
from reactor_runtime.apps.avatar.portrait import PortraitError, decode_portrait
from reactor_runtime.core.fields import InputField
from reactor_runtime.core.model import (
    ReactorEvent,
    SessionEnded,
    SessionStarted,
    StartingInputApplied,
    UploadedFile,
)
from reactor_runtime.interface.app.reactor_app import ReactorApp, _fps_is_author_pinned
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.events.decorators import event
from reactor_runtime.interface.events.errors import CommandError
from reactor_runtime.interface.internal.reactor_core import StepEnvelope
from reactor_runtime.log import get_logger

logger = get_logger(__name__)

_LIVEKIT_AVATAR_PROTOCOL: dict[str, Any] = {
    "livekit": {
        "rpc": [
            {"method": "lk.clear_buffer", "command": "clear_buffer"},
            {"method": "lk.playback_started", "message": "playback_started"},
            {"method": "lk.playback_finished", "message": "playback_finished"},
        ],
        "topics": ["avatar"],
        "media_inputs": {"lk.audio_stream": "agent_audio"},
    },
}


class ReactorAvatarApp(ReactorApp):
    """A talking avatar: speech goes in, the face saying it comes out. Experimental.

    Subclass it, declare ``fps`` and ``chunk_frames``, and write ``load()``
    and ``generate()``. Each ``generate()`` call gets a fixed length of speech
    and returns the frames of the face saying it; a model that renders in a
    pipeline returns them with a later call, with the speech they show (see
    :class:`AvatarOutput`)::

        class Talker(ReactorAvatarApp):
            fps = 16
            chunk_frames = 16
            default_portrait = "portrait.jpg"

            def load(self, config_path):
                self.engine = TalkerEngine(config_path)

            def generate(self, input: AvatarInput) -> AvatarOutput:
                if input.portrait is not None:
                    self.engine.bind(input.portrait)
                return AvatarOutput(frames=self.engine.render(input.audio))

            @session_started
            def on_session_started(self):
                self.engine.reset()

    The class serves the avatar contract on every transport:

    - **Tracks:** speech in on ``agent_audio`` (24 kHz mono, one stream per
      reply), the face on ``main_video`` and the speech with it on
      ``main_audio``. Over WebRTC a client pushes each reply as a stream; in a
      LiveKit room a participant sends it as a byte stream on
      ``lk.audio_stream``. Frames that carry no stream id, from a live track,
      are dropped: the class never guesses where a reply ends.
    - **Commands:** ``set_avatar`` (the portrait, in the starting input only),
      ``set_action`` and a ``set_<field>`` per control, ``clear_buffer``,
      ``user_speaking_state`` and ``get_state``.
    - **Messages:** ``playback_started``, ``playback_finished``,
      ``avatar_state`` and ``avatar_failed``.
    - **LiveKit:** :attr:`manifest` maps the LiveKit avatar protocol, so the
      model's ``reactor.yaml`` needs no ``runtime.livekit`` block.

    Replies play strictly in arrival order. ``generate()`` runs on one render
    thread, so commands land while it renders. A session's first call renders
    when the session starts, so its first frame is ready when a client joins.

    Experimental: this class and its contract may change in a minor release.

    Class attributes:
        fps: Required. The playout rate, in frames per second. 24,000 and
            :attr:`sample_rate` must both be whole multiples of it.
        chunk_frames: Required. The model renders video in chunks of this
            many frames: each ``generate()`` call gets one chunk's speech and
            returns one chunk.
        sample_rate: The rate ``generate()`` gets speech at, in Hz; 24,000 by
            default. Speech arrives at 24 kHz and is resampled to it.
        lookahead: Whether each call also gets the next call's speech in
            :attr:`AvatarInput.next_audio`. ``False`` by default.
        default_portrait: The portrait a session starts from without
            ``set_avatar``: an image path relative to the folder of the
            module that defines the class. ``None`` by default; a session with
            neither sends ``avatar_failed`` and renders nothing.
        buffer_size: Left unset, four chunks: the class keeps at most one
            render time plus two chunks of video queued, and one more is
            handed over without waiting.
        interrupted_frames: What ``clear_buffer`` does with the frames already
            rendered of a reply it cuts that has started going to playout:
            those queued for playout and those the model is still rendering.
            ``"drop"`` (the default) drops them and keeps the last frame on
            screen; the picture resumes from the next call, which a model whose
            frames continue from the last one it rendered shows as a jump.
            ``"play_silent"`` plays them out with the sound cut, so the picture
            carries on without a jump while the lips move silently.
            ``"play_with_speech"`` plays them out with their speech, so the face
            finishes the words it was already saying and then falls silent;
            the next reply plays after them, and the cut reply's
            ``playback_finished`` is sent once those frames have landed, with
            the speech they showed as its position. With either ``play_`` setting the
            calls rendering those frames are not interrupted
            (:meth:`on_interrupt` is not called for them). Speech not yet
            handed to the model, and every reply with no frames in playout
            yet, are dropped with every setting.
        min_queued_video_s: The least video, in seconds, kept queued ahead of
            playback while a reply plays; ``None`` (the default) for one
            chunk. A reply's next call starts once the queued video drops to
            one measured render time plus this, so between this and this plus
            one chunk stays queued: it is how far the model runs ahead of
            playback, so controls taken in when a call starts reach the screen
            that much later, and, with a ``play_`` setting of
            ``interrupted_frames``, it is part of what plays out after an
            interrupt. Speech plays at the same times whatever its value.
            A call that renders slower than usual by more than this leaves
            playback with nothing to show for that much: set it above the
            spread of the model's render times. A positive number of seconds.

    The model-server split:
        A class that writes no ``generate()`` is the application half of a
        split: ``load()`` connects to the model server ``reactor.yaml`` names
        under ``runtime.model_server``, each call goes to it with
        :meth:`ModelClient.step`, each interrupt with
        :meth:`ModelClient.signal`, and each session start resets the
        session's slot. The model half is a plain
        ``ModelServer[AvatarInput, AvatarOutput]``. Such a class that writes
        its own ``load()`` calls ``super().load(config_path)``.

    Raises:
        TypeError: When a subclass is defined with a setting of the wrong type
            or range, or instantiated without ``fps`` or ``chunk_frames``.
    """

    media: AvatarSpeech
    state: AvatarControls

    chunk_frames: ClassVar[int | None] = None
    sample_rate: ClassVar[int] = SPEECH_RATE
    lookahead: ClassVar[bool] = False
    default_portrait: ClassVar[str | None] = None
    interrupted_frames: ClassVar[InterruptedFrames] = "drop"
    min_queued_video_s: ClassVar[float | None] = None

    manifest: ClassVar[Mapping[str, Any]] = _LIVEKIT_AVATAR_PROTOCOL

    _avatar: _AvatarLoop

    def __init_subclass__(cls, **kwargs: object) -> None:
        _check_settings(cls)
        super().__init_subclass__(**kwargs)

    def __init__(self) -> None:
        super().__init__()
        cls = type(self)
        _require_settings(cls)
        if cls.buffer_size is None:
            cls.buffer_size = 4 * cast(int, cls.chunk_frames)
        self._avatar = _AvatarLoop(self)

    def load(self, config_path: Path | None) -> None:
        """Connect to the model server, for a class that writes no ``generate()``.

        A model that runs in one process overrides this to load its weights.
        """
        if type(self).generate is ReactorAvatarApp.generate:
            self._avatar.connect()

    def generate(self, input: AvatarInput, /) -> AvatarOutput:
        """Render one call: the frames of the face saying ``input.audio``.

        Runs on the class's render thread, one call at a time, while commands
        land on the model's loop. Raise to fail the session: it sends
        ``avatar_failed``, holds its last frame and renders nothing more until
        it ends. The default sends the call to the model server.

        Args:
            input: The call to render.

        Returns:
            The rendered frames, at most ``chunk_frames``.
        """
        client = self._avatar.client
        if client is None:
            raise NotImplementedError(
                f"{type(self).__name__} must define generate(), or run as the application half "
                "of a split with runtime.model_server in reactor.yaml."
            )
        return client.step(input)

    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        """Hear that an interrupt cut the call now rendering, to stop it early.

        Called on the model's loop while ``generate()`` runs on the render
        thread, once per interrupt that lands during a call that carries
        speech the class drops: any call with ``interrupted_frames = "drop"``, and
        otherwise a call of a reply that had not started playing. The call's
        result is dropped whatever it returns, so a model
        that cannot stop early ignores this; one that can returns from
        ``generate()`` sooner, with any frames, none included. The default
        sends the interrupt to the model server's ``signal()``.
        """
        client = self._avatar.client
        if client is not None:
            client.signal(interrupt)

    # -- commands -------------------------------------------------------------

    @event(
        name="set_avatar",
        description=(
            "Set the portrait the avatar renders, for the whole session, and optionally a "
            "description of what it shows (the person and the place), which a model that "
            "conditions on text renders under. Only the session's starting input can send it. "
            "Fails with `not_allowed` from any other client, "
            "`unsupported_media` when the upload is not an image, `undecodable_image` when it "
            "does not decode, and `image_too_large` above 50 megapixels."
        ),
    )
    async def set_avatar(
        self,
        image: UploadedFile = InputField(
            moderate=True, description="The portrait: one face, frontal."
        ),
        description: str = InputField(
            default="",
            max_length=8000,
            moderate=True,
            description=(
                "What the portrait shows, in free text: the person and the place. Empty for "
                "none; a model that conditions on text then uses its own."
            ),
        ),
        client: ClientInfo | None = None,
    ) -> None:
        """Decode the upload and make it, and its description, the session's portrait."""
        if client is None or not client.system:
            raise CommandError(
                "not_allowed", "Only the session's starting input sets the portrait."
            )
        try:
            portrait = await asyncio.to_thread(decode_portrait, image.data, image.mime_type)
        except PortraitError as error:
            raise CommandError(error.code, f"{image.name}: {error}") from error
        self._avatar.set_portrait(portrait, description.strip() or None)

    @event(
        name="clear_buffer",
        description=(
            "Stop the reply playing now and drop the speech not yet played. The sound stops and "
            "the last frame holds, or, as the model chooses, the frames already rendered play "
            "out, silent or finishing the words they show; `playback_finished` follows with "
            "`interrupted` true for every reply received and not yet reported: how far the one "
            "playing played (or will have played once its sound stops), 0 for one queued. "
            "Speech of a cut reply still arriving is dropped."
        ),
    )
    async def clear_buffer(self) -> None:
        """Interrupt the avatar."""
        await self._avatar.interrupt()

    @event(
        name="user_speaking_state",
        description="Whether the user is talking. While `speaking`, the avatar listens.",
    )
    def user_speaking_state(
        self,
        state: str = InputField(choices=["speaking", "idle"], description="`speaking` or `idle`."),
    ) -> None:
        """Keep whether the user is talking, for the calls planned next."""
        self._avatar.user_speaking(state == "speaking")

    @event(name="get_state", description="Answer with `avatar_state`: what the avatar shows now.")
    def get_state(self) -> AvatarState:
        """Answer with what the avatar shows now."""
        return self._avatar.state_message()

    # -- the runtime's seams ----------------------------------------------------

    def _on_loop_ready(self) -> None:
        super()._on_loop_ready()
        self._avatar.loop_ready()

    async def _dispatch_reactor_event(self, event: ReactorEvent) -> None:
        if isinstance(event, SessionEnded):
            await self._avatar.end_session()
        await super()._dispatch_reactor_event(event)
        if isinstance(event, SessionStarted):
            await self._avatar.start_session(event)
        elif isinstance(event, StartingInputApplied):
            self._avatar.starting_input_applied()

    async def _run_streamed(self) -> None:
        drops = self._gate_drops
        await self._avatar.stream(lambda: self._live.is_set() and self._gate_drops == drops)

    async def _run_requested_step(self, request: StepEnvelope) -> None:
        async with self._step_lock:
            session = self._sessions_started
            self._write_step_media(request, session)
            clip = self._avatar.take_clip()
            refusal = self._avatar.clip_refusal(clip)
            if refusal is not None:
                self._refuse_step(request, session, refusal)
                return
            accepted = self._accept_step(request)
            report = await self._avatar.render_clip(clip)
        report, files = await self._take_returned_files(report)
        self._report_step(report, session, request=accepted, files=files)


def _check_settings(cls: type[ReactorAvatarApp]) -> None:
    """Refuse a setting the class defines with the wrong type or range."""
    defined = vars(cls)
    if "chunk_frames" in defined and not _positive_int(defined["chunk_frames"]):
        raise TypeError(f"{cls.__name__}.chunk_frames must be a positive int")
    if "sample_rate" in defined and not _positive_int(defined["sample_rate"]):
        raise TypeError(f"{cls.__name__}.sample_rate must be a positive int")
    if "lookahead" in defined and not isinstance(defined["lookahead"], bool):
        raise TypeError(f"{cls.__name__}.lookahead must be a bool")
    if "default_portrait" in defined and not isinstance(defined["default_portrait"], str | None):
        raise TypeError(f"{cls.__name__}.default_portrait must be a path string or None")
    if "interrupted_frames" in defined and defined["interrupted_frames"] not in INTERRUPTED_FRAMES:
        choices = ", ".join(map(repr, INTERRUPTED_FRAMES))
        raise TypeError(f"{cls.__name__}.interrupted_frames must be one of {choices}")
    if "min_queued_video_s" in defined and not _positive_seconds(defined["min_queued_video_s"]):
        raise TypeError(
            f"{cls.__name__}.min_queued_video_s must be a positive number of seconds or None"
        )


def _require_settings(cls: type[ReactorAvatarApp]) -> None:
    """Refuse a class that leaves out ``fps`` or ``chunk_frames``, or whose rates do not fit."""
    if not _fps_is_author_pinned(cls):
        raise TypeError(f"{cls.__name__} must declare fps, its playout rate")
    if cls.chunk_frames is None:
        raise TypeError(f"{cls.__name__} must declare chunk_frames")
    fps = cls.fps
    if fps <= 0 or fps != round(fps):
        raise TypeError(f"{cls.__name__}.fps must be a whole number of frames per second")
    for rate in (SPEECH_RATE, cls.sample_rate):
        if rate % round(fps):
            raise TypeError(
                f"{cls.__name__}: {rate} Hz is not a whole number of samples per frame at "
                f"{round(fps)} fps"
            )


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _positive_seconds(value: object) -> bool:
    if value is None:
        return True
    return isinstance(value, int | float) and not isinstance(value, bool) and value > 0
