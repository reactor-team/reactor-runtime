"""What a talking-avatar model and its application exchange, and what its clients see.

The model half and the application half meet on three frozen dataclasses:
:class:`AvatarInput` (one ``generate()`` call), :class:`AvatarOutput` (what it
rendered), and :class:`AvatarInterrupt` (the call an interrupt cut). All three
pickle, so they cross to a model server as they are.

The clients see the tracks, :class:`AvatarControls` and the messages defined
here: speech in on ``agent_audio``, the face and the same speech out on
``main_video`` and ``main_audio``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from reactor_runtime.core.fields import InputField
from reactor_runtime.interface.app.input_state import InputState
from reactor_runtime.interface.events.messages import MessageField, ModelMessage
from reactor_runtime.interface.tracks import Audio, MediaInput, Output, Video

SPEECH_RATE = 24_000
"""The rate speech arrives at on ``agent_audio`` and plays at on ``main_audio``, in Hz."""

SPEECH_BUFFER_SECONDS = 120
"""How much speech ``agent_audio`` holds before dropping the oldest, in seconds.

Speech arrives faster than real time, so the track holds far more than one
reply; the class moves it out of the track every few milliseconds. This bounds
the track only: the class keeps every reply it moved out in memory until the
reply has played, with no limit on a reply's length or on how many replies
are queued. The sending agent bounds both.
"""

MAX_DELAY_CALLS = 4
"""The most silent calls a stepped clip adds for frames a model returns later, with ``audio``."""

CallKind = Literal["speech", "silent", "listening"]
"""What a ``generate()`` call renders: a reply's speech, silence, or listening."""

InterruptedFrames = Literal["drop", "play_silent", "play_with_speech"]
"""What ``clear_buffer`` does with the frames already rendered of the reply it cuts.

``drop`` drops them and keeps the last frame on screen. ``play_silent`` plays
them with the sound cut. ``play_with_speech`` plays them with their speech, so
the face finishes the words it was already saying.
"""

INTERRUPTED_FRAMES: tuple[InterruptedFrames, ...] = ("drop", "play_silent", "play_with_speech")


class AgentAudio(Audio):
    """The speech the avatar says, mono at 24 kHz, one stream per reply."""

    sample_rate = SPEECH_RATE
    buffer_seconds = SPEECH_BUFFER_SECONDS


class AvatarAudio(Audio):
    """The speech as it plays with the avatar's frames, mono at 24 kHz."""

    sample_rate = SPEECH_RATE


class AvatarSpeech(MediaInput):
    """The speech the avatar says."""

    agent_audio: AgentAudio


class AvatarMedia(Output):
    """The avatar's frames and the speech that plays with them."""

    main_video: Video
    main_audio: AvatarAudio


class AvatarControls(InputState):
    """What a client can set on an avatar. Each public field is a ``set_<field>`` command.

    A model adds controls of its own by subclassing this and naming the
    subclass in its ``state:`` annotation. A control keeps its value until a
    client sets it again, and a new session starts from the defaults. A new
    value applies from the next ``generate()`` call the class plans.
    """

    action: str = InputField(
        default="",
        max_length=1000,
        moderate=True,
        description=(
            "What the avatar does, in free text, such as 'waves with the right hand'. "
            "Kept until set again. A model that cannot act ignores it."
        ),
    )


@dataclass(frozen=True)
class AvatarInput:
    """What one ``generate()`` call renders.

    Attributes:
        call: The session's count of ``generate()`` calls, from 0.
        audio: The speech to render, ``(samples,)`` int16 mono at the model's
            ``sample_rate``: one chunk's worth, ``chunk_frames`` frames. Zeros
            for a silent or listening call, and zero-padded after the end of a
            reply.
        next_audio: The speech the next call is expected to carry, shaped as
            ``audio``, when the class's ``lookahead`` is true; ``None``
            otherwise. Zeros when no speech is queued for it yet.
        kind: ``"speech"`` for a call that carries a reply, ``"listening"``
            for one that carries none while the user talks (as
            ``user_speaking_state`` says), ``"silent"`` for any other. A model
            with no listening pose can render the last two alike.
        portrait: The portrait to render, ``(height, width, 3)`` uint8 RGB, on
            the session's first call; ``None`` on every other call.
        controls: The controls in force for this call, a copy of the session's
            :class:`AvatarControls` (or the model's subclass of it).
        portrait_description: What the portrait shows, in free text, as the
            starting input's ``set_avatar`` gave it with the portrait: the
            person and the place, for a model that conditions on text. On the
            session's first call, with ``portrait``; ``None`` on every other
            call, and when the starting input gave none.
    """

    call: int
    audio: npt.NDArray[np.int16]
    next_audio: npt.NDArray[np.int16] | None
    kind: CallKind
    portrait: npt.NDArray[np.uint8] | None
    controls: AvatarControls
    portrait_description: str | None = None


@dataclass(frozen=True)
class AvatarOutput:
    """What one ``generate()`` call rendered.

    A model that renders in a pipeline finishes a call's frames during a
    later call. It returns them with ``audio``, the speech they show, and the
    class plays the two together::

        def generate(self, input: AvatarInput) -> AvatarOutput:
            frames = self.pipeline.push(input.audio)  # the frames of the speech pushed before
            audio, self.previous = self.previous, input.audio
            return AvatarOutput(frames=frames, audio=audio)

    Attributes:
        frames: ``(N, height, width, 3)`` uint8 RGB, with ``N`` at most
            ``chunk_frames``. Without ``audio``, the frames play with the
            first ``N`` frames' worth of the call's speech; a call that
            returns fewer, as some models do on the first call of a clip, gets
            the unshown speech back at the front of the next call. ``N`` may
            be 0 only for a call the model stopped early after an interrupt
            (see ``ReactorAvatarApp.on_interrupt``), or with an empty
            ``audio``; any other empty result sends ``avatar_failed`` and the
            session renders nothing more. The frame size may change from one
            portrait to the next.
        audio: The speech the frames show, or ``None`` for the call's own.
            It must be the ``audio`` of the earliest call whose frames have
            not been returned yet, unchanged, and the frames must show all of
            it. The class keeps each call's speech until its frames come back,
            so its playback reports, interrupts and ``avatar_state`` follow
            the speech the frames show. An empty array returns no frames yet,
            as on a pipeline's first call. A call whose speech an interrupt
            cut is dropped when its frames come back; one the model stopped
            early may return no frames and no ``audio``, while earlier calls
            are still due. In a stepped session,
            the class adds silent calls after the clip until every frame of
            the clip is back, at most :data:`MAX_DELAY_CALLS`. Anything else
            sends ``avatar_failed``.
    """

    frames: npt.NDArray[np.uint8]
    audio: npt.NDArray[np.int16] | None = None


@dataclass(frozen=True)
class AvatarInterrupt:
    """The call an interrupt cut, for a model that can stop a render early.

    Attributes:
        call: The :attr:`AvatarInput.call` of the call that was rendering.
    """

    call: int


class PlaybackStarted(ModelMessage):
    """Sent when the first frame of a reply received on `agent_audio` plays on `main_video`."""


class PlaybackFinished(ModelMessage):
    """Sent once per reply, in order: when it has played to its end, or `clear_buffer` cut it.

    `clear_buffer` cuts every reply received and not yet reported: the one
    playing reports how far it played, and a queued one that never played
    reports 0. When the avatar plays the cut reply's rendered frames out with
    their speech, the one playing reports the speech they showed, sent once
    they have landed; the reports of the replies after it wait with it.
    """

    playback_position: float = MessageField(
        description="Seconds of the reply that played, or will have played when its sound stops."
    )
    interrupted: bool = MessageField(description="Whether `clear_buffer` cut the reply short.")


class AvatarState(ModelMessage):
    """What the avatar shows now: sent when it changes on screen, and in answer to `get_state`."""

    state: str = MessageField(
        description=(
            "`speaking` while a reply plays, `listening` while the user talks, `silent` otherwise."
        )
    )
    controls: dict[str, Any] = MessageField(
        description="The controls of the frame on screen, by name; an upload shows its name."
    )


class AvatarFailed(ModelMessage):
    """Sent when the avatar cannot go on in this session; no more frames follow until it ends."""

    reason: str = MessageField(description="Why the avatar stopped.")
