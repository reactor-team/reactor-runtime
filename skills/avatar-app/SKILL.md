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
- **Optional settings:** `sample_rate` (24 kHz), `lookahead`, and
  `default_portrait` (relative to the model's module). The docstring of
  `reactor_runtime.apps.avatar.ReactorAvatarApp` states each limit. When only
  silent frames are queued, ready speech calls run immediately until the
  reply's first frames replace them. A pipelined model may need more than
  one call. Later speech calls start at one measured render time plus a
  margin. After warm-up the margin is 0.1 s plus the spread of recent render
  times, capped at one chunk. With steady render times, about 0.1 s of the
  previous video remains when the next chunk arrives, so between 0.1 s and
  one chunk plus 0.1 s stays queued while a reply plays.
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
`audio`. The class plays each frame with the speech it shows, and an
interrupt decides what becomes of the frames still due (see Interrupts):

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

`clear_buffer` drops the speech not yet handed to the model, drops every reply
with no frame in playout yet, and reports every reply it cut once: the one
playing at its position, a queued one at 0.

What happens to the frames already rendered of the reply playing, queued for
playout or still with the model, is the model's: the class calls
`reactor_runtime.apps.avatar.ReactorAvatarApp.on_interrupt` with a
`reactor_runtime.apps.avatar.AvatarInterrupt` (`call` names the call rendering
the cut speech, or is `None`), and follows what it flushes with
`reactor_runtime.OutputStream.flush` (`self.output.flush`). Only flushes made
inside that call count:

```python
class Talker(ReactorAvatarApp):
    # Write nothing for the default: flush(hold=True). The frames are dropped
    # and the frame on screen holds until the next call's frames land.

    def on_interrupt(self, interrupt: AvatarInterrupt) -> None:
        # The sound stops at once; the picture plays the frames out silent,
        # and the next reply plays after them.
        self.output.flush(tracks=["main_audio"])
```

- No flush at all plays the frames out with their speech: the face finishes
  the words it was saying, the next reply plays after them, and the cut
  reply's `playback_finished` waits until they have played and reports the
  speech they showed. That keeps the voice going after `clear_buffer`, so
  check the protocol the avatar serves allows it. A later interrupt cuts
  those frames as its own flushes say.
- A flush of `main_video` flushes `main_audio` with it.
- A model whose frames continue from the last one it rendered shows the
  default as a jump; one of the other two avoids it.
- A model that can stop a render early does it here for `interrupt.call`,
  and calls `super().on_interrupt(interrupt)` to keep the default flush;
  the default also sends the interrupt to the model server in a split.
- A raise is logged and the output is flushed, as the default does.

An empty `generate()` result is only for a call the model stopped early; any
other fails the session with `avatar_failed`.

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
