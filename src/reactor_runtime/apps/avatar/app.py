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
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar, cast

from reactor_runtime.apps.avatar.contract import (
    SPEECH_RATE,
    AvatarControls,
    AvatarInput,
    AvatarInterrupt,
    AvatarOutput,
    AvatarSpeech,
    AvatarState,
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

    Subclass it, declare ``fps`` and ``frames_per_call``, and write ``load()``
    and ``generate()``. Each ``generate()`` call gets a fixed length of speech
    and returns the frames of the face saying it::

        class Talker(ReactorAvatarApp):
            fps = 16
            frames_per_call = 16
            default_portrait = "portrait.jpg"

            def load(self, config_path):
                self.engine = TalkerEngine(config_path)

            def generate(self, input: AvatarInput) -> AvatarOutput:
                if input.portrait is not None:
                    self.engine.bind(input.portrait)
                return AvatarOutput(frames=self.engine.render(input.audio))

            @session_started
            async def fresh_engine(self):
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
        frames_per_call: Required. The most frames one ``generate()`` call
            returns.
        sample_rate: The rate ``generate()`` gets speech at, in Hz; 24,000 by
            default. Speech arrives at 24 kHz and is resampled to it.
        lookahead: Whether each call also gets the next call's speech in
            :attr:`AvatarInput.next_audio`. ``False`` by default.
        default_portrait: The portrait a session starts from without
            ``set_avatar``: an image path relative to the folder of the
            module that defines the class. ``None`` by default; a session with
            neither sends ``avatar_failed`` and renders nothing.
        speech_lead_s: Start another speech call only while the video queued
            ahead of playout, silent and listening frames included, is at or
            below this many seconds; 1.5 by default. The call it starts can
            add up to one call's duration beyond it. More rides out a slow
            call; less drops less rendered speech on an interrupt.
        listen_after_s: Seconds of silence after speech before the avatar
            listens; 1.0 by default.
        buffer_size: Left unset, enough frames for ``speech_lead_s`` of video
            and two calls, so a call is handed over without waiting.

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
            or range, or instantiated without ``fps`` or ``frames_per_call``.
    """

    media: AvatarSpeech
    state: AvatarControls

    frames_per_call: ClassVar[int | None] = None
    sample_rate: ClassVar[int] = SPEECH_RATE
    lookahead: ClassVar[bool] = False
    default_portrait: ClassVar[str | None] = None
    speech_lead_s: ClassVar[float] = 1.5
    listen_after_s: ClassVar[float] = 1.0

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
            frames_per_call = cast(int, cls.frames_per_call)
            cls.buffer_size = math.ceil(cls.fps * cls.speech_lead_s) + 2 * frames_per_call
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
            The rendered frames, at most ``frames_per_call``.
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
        speech. The call's result is dropped whatever it returns, so a model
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
            "Set the portrait the avatar renders, for the whole session. Only the session's "
            "starting input can send it. Fails with `not_allowed` from any other client, "
            "`unsupported_media` when the upload is not an image, `undecodable_image` when it "
            "does not decode, and `image_too_large` above 50 megapixels."
        ),
    )
    async def set_avatar(
        self,
        image: UploadedFile = InputField(
            moderate=True, description="The portrait: one face, frontal."
        ),
        client: ClientInfo | None = None,
    ) -> None:
        """Decode the upload and make it the session's portrait."""
        if client is None or not client.system:
            raise CommandError(
                "not_allowed", "Only the session's starting input sets the portrait."
            )
        try:
            portrait = await asyncio.to_thread(decode_portrait, image.data, image.mime_type)
        except PortraitError as error:
            raise CommandError(error.code, f"{image.name}: {error}") from error
        self._avatar.set_portrait(portrait)

    @event(
        name="clear_buffer",
        description=(
            "Stop the reply playing now and drop the speech not yet played. The sound stops and "
            "the last frame holds; `playback_finished` follows with `interrupted` true for every "
            "reply received and not yet reported: how far the one playing played, 0 for one "
            "queued. Speech of a cut reply still arriving is dropped."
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
    if "frames_per_call" in defined and not _positive_int(defined["frames_per_call"]):
        raise TypeError(f"{cls.__name__}.frames_per_call must be a positive int")
    if "sample_rate" in defined and not _positive_int(defined["sample_rate"]):
        raise TypeError(f"{cls.__name__}.sample_rate must be a positive int")
    if "lookahead" in defined and not isinstance(defined["lookahead"], bool):
        raise TypeError(f"{cls.__name__}.lookahead must be a bool")
    if "default_portrait" in defined and not isinstance(defined["default_portrait"], str | None):
        raise TypeError(f"{cls.__name__}.default_portrait must be a path string or None")
    for name in ("speech_lead_s", "listen_after_s"):
        value = defined.get(name, 0.0)
        if (
            not isinstance(value, int | float)
            or isinstance(value, bool)
            or not math.isfinite(value)
        ):
            raise TypeError(f"{cls.__name__}.{name} must be a finite number of seconds")
        if value < 0 or (name == "speech_lead_s" and name in defined and value == 0):
            raise TypeError(f"{cls.__name__}.{name} must be above 0")


def _require_settings(cls: type[ReactorAvatarApp]) -> None:
    """Refuse a class that leaves out ``fps`` or ``frames_per_call``, or whose rates do not fit."""
    if not _fps_is_author_pinned(cls):
        raise TypeError(f"{cls.__name__} must declare fps, its playout rate")
    if cls.frames_per_call is None:
        raise TypeError(f"{cls.__name__} must declare frames_per_call")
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
