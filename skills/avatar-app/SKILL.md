---
name: avatar-app
description: "Build a talking-avatar model on ReactorAvatarApp (reactor_runtime.apps.avatar): speech in, the face saying it out, over WebRTC, in LiveKit rooms and in stepped sessions. Use when writing a new avatar model, moving an avatar that writes its own run() onto the class, adding controls to one, splitting one across a model server, or reviewing one. Covers what the model writes, the class settings, what generate() gets and returns, the wire contract clients see, interrupts, failures, stepped sessions and the split. The class is experimental and may change in a minor release."
---

# A talking avatar on ReactorAvatarApp

A talking-avatar model turns speech into video of a face saying it. Every
such model needs the same loop: replies arriving in pieces, deciding what to
render next, idle and listening video, pairing frames with their speech, a
playout clock, interrupts, playback reports and the portrait.
`reactor_runtime.apps.avatar.ReactorAvatarApp` is that loop. A model declares
its pacing and writes `load()` and `generate()`; the class does the rest.

It is experimental: the class and its contract may change in a minor release.
Its portrait decoding needs `reactor-runtime[avatar]` in the model's
requirements.

## What the model writes

```python
from reactor_runtime import session_started
from reactor_runtime.apps.avatar import AvatarInput, AvatarOutput, ReactorAvatarApp


class Talker(ReactorAvatarApp):
    fps = 16
    chunk_frames = 16           # 1.0 s of video per generate() call
    default_portrait = "portrait.jpg"

    def load(self, config_path):
        self.engine = TalkerEngine(config_path)

    def generate(self, input: AvatarInput) -> AvatarOutput:
        if input.portrait is not None:
            self.engine.bind(input.portrait)
        return AvatarOutput(frames=self.engine.render(input.audio, action=input.controls.action))

    @session_started
    def on_session_started(self):
        self.engine.reset()
```

- **Required settings:** `fps` and `chunk_frames`. Both 24,000 and
  `sample_rate` must be whole multiples of `fps`.
- **What `chunk_frames` is:** the model renders video in chunks of this many
  frames, as it was trained to; each `generate()` call gets one chunk's speech
  and returns one chunk. The class needs it before the first call, to know how
  much speech to hand over and when enough of a reply has arrived.
- **Optional settings:** `sample_rate` (24 kHz), `lookahead`,
  `default_portrait` (relative to the model's module), `interrupted_frames`
  (see Interrupts) and `min_queued_video_s`. The docstring of
  `reactor_runtime.apps.avatar.ReactorAvatarApp` states each limit. The class
  starts the next chunk of a reply once the queued video drops to one measured
  render time plus `min_queued_video_s` (one chunk unless set), so that much
  to that much plus a chunk stays queued while a reply plays. A model whose
  render times vary little sets it lower, above their spread, to bring the
  picture closer to the speech and shorten what plays out after an interrupt.
- **Reset per session** in a `@session_started` hook. The class runs it before
  the session's first call and never while a call renders.
- **Never write `run()`**, and never a private name the class already uses: a
  subclass that defines one fails when it is defined.

## What generate() gets and returns

`generate()` runs on one render thread, one call at a time, so commands land
while it renders. Each call gets a `reactor_runtime.apps.avatar.AvatarInput`:

- `audio`: one chunk's speech, int16 mono at `sample_rate`. Silent and
  listening calls carry zeros.
- `kind`: `"speech"` for a call that carries a reply, `"listening"` for one
  that carries none while the user talks (`user_speaking_state`), `"silent"`
  otherwise. A model with no listening pose renders the last two alike.
- `portrait`: RGB, on the session's first call only.
- `portrait_description`: what the portrait shows (the person and the place), as the
  starting input's `set_avatar` gave it, on the same first call; `None` when it gave none. A
  model that conditions on text renders under it in place of its own scene prompt.
- `controls`: the session's controls for this call, `action` included.
- `next_audio`: the next call's expected speech, with `lookahead = True`.

It returns a `reactor_runtime.apps.avatar.AvatarOutput` with up to
`chunk_frames` frames. Fewer is fine: the speech they did not show leads
the next call. A raise fails the session: it sends `avatar_failed`, holds the
last frame and renders nothing more until the session ends.

A model that renders in a pipeline, finishing a call's frames during a later
call, returns them with `audio`: the `input.audio` of the call they show, the
earliest still due, unchanged. Its first call returns no frames and an empty
`audio`. The class plays each frame with the speech it shows, and with the
default `interrupted_frames` drops the frames of speech an interrupt cut:

```python
def generate(self, input: AvatarInput) -> AvatarOutput:
    frames = self.pipeline.push(input.audio)  # the frames of the speech pushed before
    audio, self.previous = self.previous, input.audio
    return AvatarOutput(frames=frames, audio=audio)
```

## Controls

Every avatar has `action`. A model adds its own by subclassing
`reactor_runtime.apps.avatar.AvatarControls` and naming the subclass in a
`state:` annotation. Each field becomes a `set_<field>` command, keeps its
value until set again, and applies from the next call the class plans.

## What clients see

The contract is the same on every transport:

- `agent_audio` in: 24 kHz mono, one stream per reply. A WebRTC client pushes
  each reply as a stream (`TrackFrames.stream_id` in `PushFrames`); a LiveKit
  participant sends a byte stream on `lk.audio_stream`. Frames without a
  stream id, from a live track, are dropped.
- `main_video` and `main_audio` out.
- Commands: `set_avatar` (starting input only; the portrait, and optionally a `description` of
  it), `set_action` and the model's
  controls, `clear_buffer`, `user_speaking_state`, `get_state`.
- Messages: `playback_started`, `playback_finished` (once per reply),
  `avatar_state` (on a change on screen), `avatar_failed`.

The class keeps each reply's speech in memory until it has played, with no
limit on a reply's length or on how many replies are queued; the 120-second
buffer of `agent_audio` bounds only the track. The sending agent bounds both.

The class's `manifest` maps the LiveKit avatar protocol, so the model's
`reactor.yaml` has no `runtime.livekit` block. Replies play strictly in the
order they arrived.

## Interrupts

`clear_buffer` drops the speech not yet played and reports every reply it cut
once: the one playing at its position, a queued one at 0. An empty
`generate()` result is only for a call the model stopped early; any other
fails the session with `avatar_failed`.

What happens to the frames already rendered of the reply playing, queued for
playout or still with the model, is the class setting `interrupted_frames`
(`reactor_runtime.apps.avatar.ReactorAvatarApp` documents it):

- `"drop"`, the default: they are dropped and the frame on screen holds. The
  picture resumes from the model's next call.
- `"play_silent"`: they play out with the sound cut, so the picture carries on.
- `"play_with_speech"`: they play out with their speech, so the face finishes
  the words it was already saying. Its `playback_finished` is sent once those
  frames have landed, with `playback_position` the speech they showed. The
  next reply plays after them.

A model whose frames continue from the last one it rendered, so that dropping
frames shows as a jump, picks one of the `play_` settings.

A model that can stop a render early writes `on_interrupt()`: the class calls
it, from the model's loop, with the call that was rendering, when that call's
frames are dropped. The call's result is dropped whatever it returns, so a
model that cannot stop early writes nothing.

## Stepped sessions

A step request carries a whole clip on `agent_audio` in its `media_input`, and
gets back the video of the avatar saying it, with the speech, and
`{"frames", "seconds"}` as data. The clip is as long as its speech, to the
whole frame. A request with no speech is refused. A raise in `generate()`
fails the step and the session, as in a streamed one, and later requests are
refused.

## Splitting across a model server

To share one GPU between sessions, the application half writes no
`generate()`: it is only the settings. `reactor.yaml` names the model half
under `runtime.model_server`, a plain `ModelServer[AvatarInput, AvatarOutput]`
whose `signal()` receives the `reactor_runtime.apps.avatar.AvatarInterrupt`.
The class connects in `load()`, resets the session's slot at each session
start, and goes down with the model server. The rules of the split are in
`skills/application-model-isolation`.
