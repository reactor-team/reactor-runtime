# Waypoint example

An explorable world. A client uploads a seed frame, and the model generates
four frames per step from it, steered live by keyboard and mouse controls. The
model is Overworld's Waypoint 1.5, driven through the upstream
[`world_engine`](https://github.com/Overworldai/world_engine) package.

This example is the reference for splitting an application into two halves:

- `waypoint_model.py` is the model. It holds the engine, its world, and its
  step index behind three methods, `load`, `generate`, and `reset`. It imports
  nothing from `reactor_runtime` and runs in a notebook.
- `waypoint.py` is the application. It declares what the client can set and
  what it receives, decides when a step can happen in `process_input`, forwards
  the step to the model in `generate`, and turns the result into frames and
  messages in `process_output`.

The two meet on two dataclasses, `WaypointInput` and `WaypointResult`.
The application never reads the model's engine; what it needs to know about a
step rides in the result.

When `generate` raises, the exception reaches `process_output` as
`outcome.error`, and the application decides. This example re-raises: the
model's only own error, `NotSeeded`, cannot happen because `process_input`
refuses a step before it has a seed, so anything that does arrive is a bug or
a GPU failure, and ending the session with an error beats serving a frozen
world. A model with an error it expects recovers there instead: reset the
engine, send a message, return `None`, and the loop continues.

## Run

This directory is a `reactor` workspace: `reactor.yaml` names the model and
defines the image in its `build:` block, and `requirements.txt` lists the
model's own dependencies. The `build:` block declares `cuda_version`, because
the engine compiles kernels at load, `git` as a system package, because
`world_engine` installs from its git tag, and `UV_INDEX_STRATEGY` in
`build_env`, because `world_engine`'s build needs a `setuptools` newer than
the one the PyTorch index carries. There is nothing to install on your
host but the CLI and Docker.

```sh
cd examples/waypoint
reactor build --no-dockerfile
reactor run --gpus all
```

`--no-dockerfile` renders the image from `reactor.yaml`'s `build:` block.
`build.runtime_version` must match the `reactor-runtime==<version>` pin in
`requirements.txt`; bump both together to upgrade.

`reactor run` serves WebRTC signaling on `http://localhost:8080`. Connect from
the [Reactor Sandbox](https://reactor-sandbox.vercel.app/) (pick **Local
(Direct)**) and upload an image with `set_image`; frames start on the next
step.

`config.yml` holds the model's own settings: the quantization, the device,
and how many idle steps to run at load so the compiled kernels are ready
before the first client waits on them.

## Weights

The weights are the Waypoint-1.5-1B checkpoint on Hugging Face, pinned to a
commit in `reactor.yaml`'s `runtime.weights_path`. `reactor run` downloads
that revision once into the local Hugging Face cache (the whole repository,
about 11 GB; it asks first, and `--yes` skips the question) and mounts it in
the container. The application resolves the mount with `get_weights_path()`
and passes it to the model half's `load()`, which hands the directory to the
engine. The model half never imports `reactor_runtime`.

A deploy names the same reference, so Reactor stores the files and syncs them
to each instance:

```sh
reactor deploy production --gpu NVIDIA_RTX6000_PROx1 \
  --weights hf://Overworld/Waypoint-1.5-1B@391f92827075edcf4a8b3c8a2ddae010698f8636
```

The checkpoint's `config.yaml` names a separate autoencoder, about 23 MB,
which the engine downloads from Hugging Face when the model loads.

## Commands

Every public field on `WaypointState` is a generated `set_<field>` command.
`set_image`, `reset` and `save_view` are written by hand: the upload is decoded
and fitted into the seed frame rather than stored, and the other two need no
field.

- `set_image` upload the seed frame (PNG or JPEG, fitted to 1280x720). The
  next step starts a new world from it.
- `set_paused` `true` holds generation on the last frame; `false` resumes.
- `set_action` movement shorthand: `idle`, `forward`, `back`, `left`, `right`,
  `forward_left`, `forward_right`, `back_left`, `back_right`.
- `set_buttons` extra pressed keycodes as a comma-separated list, for example
  `32,16`.
- `set_mouse_x`, `set_mouse_y` mouse velocity, held until changed; send `0` to
  keep the view still.
- `set_scroll_wheel` `-1`, `0`, or `1`, held until changed.
- `reset` restart the world from the current seed frame.
- `save_view` save the last frame as a PNG to download (see
  [Saved views](#saved-views)).

Every control is held: the model reads the current value of each field on
every step, so a client sends a value once and sends the rest value when the
input stops, the way a held key or a joystick axis works.

The model sends `waypoint_status` on connect, as the reply to
`set_image` and `reset`, and every 50 steps: whether a seed is set, whether
generation is paused, and the index of the last completed step. Each frame on
`main_video` carries `{"step": n}` as metadata.

## Saved views

`save_view` shows how a model hands a client a file: it saves the last frame with
`Artifact`, at the path `views/1`, then `views/2`, and so on. The command answers
with a `view_saved` message once the file is complete, and the client downloads it
over HTTP, also after the session has ended:

```sh
curl localhost:8080/sessions/$SESSION/artifacts                      # what was saved
curl localhost:8080/sessions/$SESSION/artifacts/views/1/view.png -o view.png
```

`$SESSION` is the `session_id` given to `POST /start_session`. A session started
without one gets one from the runtime, and the `artifact_submitted` entry on
`GET /events` carries it. The runtime keeps an artifact for 30 minutes.

## Stepped session

The application writes the three step hooks and leaves `run()` to the
runtime, so the same code serves a stepped session, where the world advances
one step per client request instead of streaming. Start the session with
`"generation": "stepped"`; each request sets the controls through `state` and
runs any command, and its result carries the step's four frames on
`main_video`, each with its `{"step": n}` metadata. A step `process_input`
refuses, while paused or before a seed, answers `REFUSED` and takes no number.
With the Python SDK, version 1.13.0 or later (`Reactor.step()`):

```python
from reactor_sdk import Reactor, StepCommand

reactor = Reactor("waypoint", local=True, generation="stepped")
await reactor.connect()

seed = await reactor.upload_file("seed.png")
result = await reactor.step(commands=[StepCommand("set_image", {"image": seed})])
frames = result.track("main_video").frames        # four frames, the first step

result = await reactor.step(state={"action": "forward", "mouse_x": 0.2})
result = await reactor.step()                      # the controls hold
```

The `waypoint_status` that `set_image` and `reset` return reaches the client
as a message of its own, apart from the step's result.
