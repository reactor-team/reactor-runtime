# The port: a research repo becomes a `ReactorApp`

This file is how the port is written, in both porting skills. What it starts from depends on the skill:

- **[`port-model`](../SKILL.md), Phase 2.** A source repo, read against its weights directory. Nothing
  has run. Where a section names the baseline, the replay or a run on a node,
  [`port-additions.md`](port-additions.md) §1 says what takes its place.
- **[`port-model-with-gpu`](../../port-model-with-gpu/SKILL.md), Phase 4.** A repo whose own example
  already ran in your image, a baseline recorded from it, a source that already generates one chunk per
  call, and a weights root on the node with every hub dependency removed.

The output is a model directory that serves the same computation through the step loop.

The rules the finished class must satisfy, which half a line belongs to, and
how the two halves meet are in
[`application-model-isolation`](../../application-model-isolation/SKILL.md).
Read it first; this file does not restate it. What follows is what a repo with
no runtime in it needs on top of those rules, and the facts of the current runtime release that a port depends on.

Runtime facts below cite public names under `reactor_runtime` and their
docstrings, which are the runtime's reference; read the docstring when a detail
matters. They are re-read at every release bump (see
[`maintaining-examples`](../../maintaining-examples/SKILL.md)), and a unit test
imports every name the skills write in full as `reactor_runtime.<name>`.

## Start from the reference example

Copy the shape of [`examples/waypoint/`](../../../examples/waypoint/README.md):
a GPU model with weights, two modules (`waypoint.py` is the application half,
`waypoint_model.py` the model half), a config file the runtime hands to
`load()`, a `reactor.yaml` with no Dockerfile, and a GPU-free unit test in
`tests/unit/examples/test_waypoint.py`. Its model half loads the checkpoint
from the weights root the application passes to `load()`, as a ported model
does (below).

```
<model>/
  reactor.yaml          # $schema, model:, runtime:, build:
  requirements.txt      # the source's dependencies, pinned
  config.yml            # read by the model half's load(); the runtime only passes the path
  <app>.py              # application half: ReactorApp, state, commands, hooks
  <model>_model.py      # model half: plain class, load / generate / reset
  <vendored source>/    # the research code, whole, at the baseline commit
  tests/                # GPU-free tests
```

## 1. Pin the complete source

For a standalone port, copy the research repo into the model directory **whole**, at one pinned commit
(with a GPU node, the commit the baseline recorded) plus the streaming refactor's commits when
there were any, with its licence file. Edit it in place and keep the edits
small enough to read as a diff against that commit. Do not cherry-pick the
modules the example imports: research code reaches helpers through dynamic
imports, config-named classes and relative paths, and a partial copy fails at
the first code path the example did not exercise.

For a Cookbook contribution, check out the pinned source in `build.run` and put edits to upstream
modules in `upstream_patched/`. Follow the [Cookbook authoring guidelines](https://github.com/reactor-team/reactor-cookbook/blob/main/GUIDELINES.md)
for loading and verifying those modules.

The model half wraps the pinned source. It imports nothing from
`reactor_runtime`, so the replay driver and the unit tests can construct it
without a server.

## 2. Classify every argument of the original

List every argument the source's entry point takes — CLI flags, config keys,
function parameters, constants buried in the example script — and give each
exactly one kind: serving config, session setup or live control, as defined
in [patterns/README.md](../patterns/README.md) ("Three axes per input"), or delete
it when it exists only for the offline script (output
paths, `--num_frames` / `--max_chunks` caps, video writers, progress bars). The
split for client inputs is the one proposed at the start of the run, and
confirmed or taken as default. Settle it before writing any command, because it
fixes the request API, what `reset` must clear, and which shapes the warm-up
must cover.

Then write the input table of [patterns/README.md](../patterns/README.md): one row per client
input with its modality, role, kind and command. The standard there fixes the lifecycle
(`start`, the `paused` field, `reset`), the events (`state_update`, `chunk_complete`) and the
command for each concept; follow it rather than the source's own names, so a client that drives one
ported model drives the next.

The model half and the config file hold no default for any client input; values
the source's example hard-codes go to whatever tests the port: the session client, or with a GPU
node the baseline's conditions file.

Keep arguments low-level: each says how an input enters the model, never what
it is for. A flag that rewrites the prompt and picks a clip length for a "use
case" makes `prompt` and the length mean something else whenever it is on. The
prompt reaches the model exactly as the client sent it.

### Proposing what is session setup and what is a live control

Start from the code: an input
the source consumes inside its per-chunk loop changes during play; one it encodes once before the
loop is session setup. Then correct for what an
interactive model needs. A research script often fixes the prompt or the actions for the whole run
only because it renders one offline video, while a person playing the model changes them between
turns. When the architecture can take a new value at a chunk boundary (the text or action
conditioning is applied per chunk, or can be re-encoded there), propose the prompt and the actions
as live controls even though the source never changes them; say so in the proposal, and say what the
architecture does with the change. A value that changes mid-run where the source never did has
nothing in the source to compare against: a replay against a baseline proves only the schedule the
source ran, and the person judges the mid-run change by playing it.

### Read from the code, never asked

- **Starting.** The model waits until the client has set what it needs and starts generation on the
  client's command. The model half carries no default prompt, image or action; values the source
  hard-codes in its example script stay out of the model (with a GPU node they go into the baseline's
  conditions file), and a person playing the port enters their own.
- **An empty prompt is a value.** A prompt the client sets to empty (or to only spaces, which strip
  to empty) is accepted and encoded as the source encodes the empty string, the way a text-to-video
  model's unconditional branch already does. What the model refuses is starting before the client
  has sent a prompt at all. Refuse the empty prompt only when the source's own code fails on it, and
  say so in the report.
- **Clients per session.** One client per session. Several clients sharing one session (spectators,
  multiplayer) is a product feature added later, not part of a port.
- **Playback fps.** Nothing to decide up front. Read the frame rate the model was trained at from
  the source's config or its video writer, port the model, and measure how fast it generates. The
  report sets the two side by side. Slower means it does not keep up, and the gap is reported.
  Faster leaves the person a choice afterwards: keep the faster playback (motion a little quicker
  than trained, often fine), or pace output down to the trained rate.
- **Output tracks and weight loading.** Read from the code. Only a case the code leaves genuinely
  ambiguous becomes a question.

## 3. Weights: one root, local paths, the checkpoint asserted

The application's `load(self, config_path: Path | None)` receives the path
`runtime.config` names; the runtime parses nothing in it. The application
resolves the weights root once, with `reactor_runtime.get_weights_path()`
(`$REACTOR_WEIGHTS_PATH` when set, else `~/.cache/reactor_registry`; see its
docstring), and passes it on: `self.engine.load(config_path, get_weights_path())`.
The model half imports nothing from `reactor_runtime`
([`application-model-isolation`](../../application-model-isolation/SKILL.md)
rule 1 and checklist item 14), so it never calls `get_weights_path()`; it joins
the relative paths its config names onto the `weights_root` it was given. The
config names each weight as a path **relative to that root**, in the exact
layout of the weights directory, so the tree you serve from is the tree the config
expects. Passing the root as an argument is also what keeps
`DistributedRunner(..., load_kwargs=...)` in §4 a one-line change.

- Every hub load is rewritten to a local path
  ([`weights.md`](weights.md) §2); in the model half the
  root is the `weights_root` argument, so `from_pretrained(f"{root}/<subdir>")`
  reads `from_pretrained(weights_root / "<subdir>")`.
- Assert the checkpoint you loaded is the one you meant to load (with a GPU node, the one the
  baseline used): compare a
  recorded fact (file size, a tensor shape, a config hash, a step counter in
  the checkpoint) and raise from `load()` on a mismatch. Two releases of one
  model often share file names and differ in contents, and a mismatched
  checkpoint loads cleanly and produces plausible, wrong output.
- Do the heavy imports (`torch`, the vendored package) inside `load()` or the
  model half's module, so the application module imports on a machine without
  a GPU — the schema render and the unit tests depend on it.

## 4. Multi-GPU: `DistributedRunner`

When the source needs more than one GPU, keep the model half one class and run
it on every rank with `reactor_runtime.distributed.DistributedRunner`
(`DistributedRunner`, `DistributedWorker`, `RankDesync`, `WorkerCrashed`,
`WorkerTimeout` are its exports). Call `start()` from `load()`; it waits up to
`start_timeout` (default 3600 s) for every rank to load, and each `generate()`
or `reset()` call may take up to `call_timeout` (default 30 s), as
`reactor_runtime.distributed.DistributedRunner`'s docstring states. Set `call_timeout` above
the slowest step the model ever takes, first step included.

```python
# in the application's load()
self.engine = DistributedRunner(Engine, world_size=cfg["world_size"],
    load_kwargs={"config_path": str(config_path), "weights_root": str(get_weights_path())},
    call_timeout=cfg["call_timeout_s"])
self.engine.start()
```

- **The GPU count is a decision of the port, written down once.** It is the
  number of GPUs the model needs, chosen when the port is planned. Keep it in
  the model's config and pass it as `world_size`; never derive it from the GPUs
  the machine shows. Give the deployment at least that many with
  `--gpu TYPExN`: the GPU type and count are environment settings, not part of
  `reactor.yaml`. When fewer are visible, the runner fails at start, before
  `load()`, with an error naming both counts
  (`reactor_runtime.distributed.DistributedRunner`); the port needs no check of
  its own.
- **Only paths and scalars in `load_kwargs`**, and only `generate()` and
  `reset()` cross the runner. Anything else the application read from the
  engine (an example input, a load report) moves into a torch-free helper, or
  into a log line on each rank.
- **Rank 0's result is the one returned.** When the ranks compute separate parts
  of the output, rank 0's `generate()` collects them and returns the whole.
- **The usual model-side split is Ulysses sequence parallel: every rank holds
  the whole input.** The runner sends every rank the same request; each rank
  runs the whole model on it, and the model's own attention code splits the
  sequence across ranks and gathers it back. The runtime selects no split. So every random tensor must also be the same on every rank. Resolve a
  random seed (`-1`) once in the application and pass the number in the input;
  then rank 0 draws each random tensor and broadcasts it, or every rank seeds the
  same generator. Randomness drawn per rank makes the ranks diverge with no
  error. A port that splits the work another way states what each rank holds.
- **Warm-up runs the same calls, in the same order, on every rank**, with no
  branch on the rank. Collectives pair up across ranks by their order: each
  rank's n-th collective meets every other rank's n-th. A call that one rank
  runs and another skips shifts that pairing, so the ranks wait on each other
  for good (a deadlock, or a mismatched exchange when the sizes happen to
  agree), until `call_timeout` raises `WorkerTimeout`. Calls made through the
  runner reach every rank in the same order on their own.
- **Every rank fails together at load.** If one rank raises while another
  already waits in a collective, the waiting rank hangs until NCCL's own
  timeout. Agree before the first collective of warm-up:

  ```python
  err = None
  try:
      self._load_weights(weights_root)
  except Exception as e:                    # keep it; raise after every rank knows
      err = e
  flag = torch.tensor([1 if err else 0], device=self.device)
  torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
  if err: raise err
  if flag.item(): raise RuntimeError(f"rank {self.rank}: another rank failed to load; see its traceback")
  ```

  An error on one rank inside a step still becomes a `WorkerTimeout` after
  `call_timeout`.
- **Ranks other than 0 log at WARNING and above**, so N ranks do not write N
  copies of every line. A line each rank must show (its load report, its memory
  use) is logged at WARNING when `rank > 0`.
- **`TORCH_DISTRIBUTED_DEBUG=DETAIL`** in the environment while bringing the
  port up: a mismatched collective then fails with each rank's shape instead of
  hanging.

## 5. Session setup, live controls, and where encoding happens

Session setup inputs travel once, before the first step, and the application hands them
to the model inside the step input on the first step after they change (the
`seed_id` / `applied_seed_id` handshake in `examples/waypoint/waypoint.py` is the
pattern). Live controls ride every step input.

- **A setter stores; it does not compute.** A command handler validates,
  decodes and stores the newest value. Text encoding, VAE encoding of an image
  and every other GPU cost happens in the model half, once, at the step boundary
  that applies the value (or before streaming starts, when that encode measured
  alone would stall the first step). A value superseded before then is never
  encoded. A user can send several prompt changes inside one
  step interval; encoding in the setter pays for every one of them on the loop
  that is also serving the stream.
- **Encode only what is new.** Cache an encoded condition by value for the life
  of the session; a repeated value is not encoded again.
- **A session setup input that implies one-time work** (encoding a first frame) runs
  that work once, on the step that applies it. If that work draws random
  numbers, it must run exactly as often as in the source: calling it per step
  advances the generator and the output diverges for no visible reason.
- **Actions enter the model in the form it was trained on.** Movement takes the commands of
  [patterns/movement.md](../patterns/movement.md) and a pointer those of
  [patterns/pointer.md](../patterns/pointer.md), whatever the model was trained on; the port converts
  them to that form. Read how the source turns an
  action into a tensor before writing the conversion: held keys as a one-hot or a direction
  vector, camera or mouse look as continuous angles or as direction plus speed, a click as
  coordinates normalised to the output frame, a drag as a sequence of points. A drag, or several
  fingers at once, gives a variable number of points; bring it to the fixed shape the model takes
  (a fixed point count, resampled or padded with a mask) on arrival, so it adds no compile shape
  ([§6](#6-warm-up-covers-every-shape-a-client-can-produce)). Coordinates are relative to the frame
  the client sees, so state in the command's description which frame and which corner is the origin.
  A point or a drag that spans several chunks is split by chunk the way the source consumes it.
- **`reset` and session end clear every session setup input on every rank.** A stale
  reference image raises nothing; it silently conditions the next session. Put each in
  its hook: per-session defaults are restored in `@session_started`, where the runtime
  has built a fresh state; teardown and `self.engine.reset()` go in `@session_ended`.
  Neither goes in `@connected` / `@disconnected` behind a client counter: when the
  session itself ends, its connections are torn down without `@disconnected` (see that
  decorator's docstring), so the counter never returns to zero and the next session
  runs on the last one's state.
- **A seed reset invalidates in-flight chunks.** Extend the
  [`seed_id` / `applied_seed_id` handshake](../../../examples/waypoint/waypoint.py) by advancing
  `seed_id` on every reset, even when the seed image stays the same. Echo the input's `seed_id` in
  each result. In `process_output()`, drop a result with an old ID before updating `applied_seed_id`
  or publishing frames or progress. Test a reset while a chunk is in flight.

## 6. Warm-up covers every shape a client can produce

Everything that compiles, autotunes or captures runs inside `load()`, before
the server reports ready. Warm the real path end to end:

- **Both shapes of an optional input** — with and without the image condition,
  with and without a reference. Presence changes which graphs are traced, and
  a shape first seen by a user pays the compile in front of them. One measured
  case: an image-conditioned warm-up moved startup from about one minute to
  about five, all of it before ready, which is where it belongs.
- **Client-sized inputs**, not target-sized ones. Synthesize the warm-up frame
  at a size a client sends, so the resize actually runs. A warm-up frame
  already at the target size made the resize a no-op, and the first real step
  recompiled for 44.6 s against a 1.9 s steady state.
- **Fixed shapes on arrival.** An input that would change a tensor shape — a
  prompt of any length, an image of any size — is padded or fitted to one shape
  in the handler, so the warm-up set is finite.

## 7. Refusals raise `CommandError`

A command that cannot be applied raises `CommandError(code, message)`. `code` is
a short, stable `snake_case` token a client branches on; `message` is prose for
a person. Never send an error message and return.

What each caller sees, verified against the current SDKs:

| Caller | On a raised `CommandError` |
|---|---|
| Python SDK `send_command` | raises `ReactorError` carrying the code and message |
| JS SDK 3.x `sendCommand` | never rejects: resolves `undefined` and emits `error` with a `ReactorError` whose `operation` is `"sendCommand"` and `command_code` is your code; also readable from `getLastError()` |
| A session started with a step count | a starting command that raises ends the session and fails its remaining steps ([`application-model-isolation`](../../application-model-isolation/SKILL.md) rule 7) |

Catch what a check raises (a decoder's `ValueError`, Pillow's
`DecompressionBombError`) and re-raise it as a `CommandError` with its own code,
as `set_image` in `examples/waypoint/waypoint.py` does. Any other exception
reaches the client as a generic `internal_error`, with the detail kept in the
log.

## 8. Descriptions are the product surface

The schema is generated from your code, and the descriptions are what a
client author reads.

- Every **command** description answers four things: what it does, when it is
  valid, what it answers with, and which failure codes it raises
  (`"Fails with unsupported_media when …"`).
- Every **field** description answers three: what it means and in what units,
  when a change takes effect, and how it interacts with other fields.
- Wrap an `UploadedFile` parameter in `InputField(description=…)`.
- Name `ModelMessage` classes for what they carry, with no model-name prefix,
  and start each docstring with "Emitted …".
- Send one state snapshot message: from `@connected`, as the reply of each
  hand-written command, and from `process_output()` on the step that applies a
  change made through a generated setter (which itself answers with nothing).
  A client that joins late or misses a reply recovers from the next snapshot.
- **Mark what needs moderation.** Every input a person fills freely, free text
  and uploaded files (the prompt, a first frame, references), is declared with
  `InputField(..., moderate=True)`; bounded fields (choices, numbers) stay
  unmarked. The schema publishes the mark as `x-reactor-moderate`; the runtime
  checks nothing itself, and whether a deployment checks a marked field is its
  decision, taken from that schema. `InputField`'s docstring has the rule;
  the Reactor Cookbook's `models/lingbot-world-v1-fast` marks its prompt and
  image this way.

## 9. The manifest and the runtime pin

The block below is the manifest of a port that is built and served on a GPU node. For a port that is
deployed with `reactor deploy`, write the manifest that [`reactor-yaml.md`](reactor-yaml.md) shows
instead: the name is `<org>/<name>`, and the version, the description and the GPU count are not in the
file. The runtime pin and the offline switches below apply to both.

```yaml
$schema: reactor/v2
model:
  name: <slug>
  version: v0.1.0
  description: |
    One paragraph a client author reads.
  resources:
    gpu:
      count: <GPUs the source needs>
runtime:
  import: <app module>:<Class>
  config: config.yml
build:
  runtime_version: "<latest release, looked up>"
  cuda_version: "<the version the source's torch build needs>"
  system_packages: [git]
  python_requirements: requirements.txt
```

`build.runtime_version` is the one exact pin of the runtime: the latest full release, looked up every
time (`gh release view -R reactor-team/reactor-runtime --json tagName -q .tagName` prints it; the default
`reactor init` writes can be older). With a GPU node, take `build:` from the source workspace unchanged —
the source and the port run in one environment, which is what makes the
replay comparison clean. Add the offline switches
(`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) as [`weights.md`](weights.md) §2 says.

Render the schema to check the contract. It needs the runtime and the modules the application half
imports, and no GPU, torch or weights.

- **With a GPU node**, render it inside the image:

  ```sh
  python -m reactor_runtime.schema --path . --version v0.1.0 --out schema.json
  ```

- **Without one**, render it on the machine you work from, with the published runtime at the pin of
  `build.runtime_version`:

  ```sh
  uv run --no-project --with "reactor-runtime==<build.runtime_version>" \
    python -m reactor_runtime.schema --path . --version v0.1.0 --out schema.json
  ```

  Add `--with <package>` for each light module the application half imports at the top of its file
  (numpy, pillow, pyyaml). If the import asks for torch or the vendored model, do not install them:
  the application half then loads the model at import time, which the
  [application-model-isolation](../../application-model-isolation/SKILL.md) skill forbids. Move
  that import into `load()`.

Read the schema: every command, field, default, value set and description is what §2 and §8 decided.

## 10. Runtime facts a port relies on

Each names the public symbol whose docstring states it.

- **The step loop decides replay.** Do not override `run()` or
  `submit_command()`. A class that keeps both can serve a stepped session,
  one step per request with state, commands and frames in the request
  (`reactor_runtime.ReactorApp.supports_stepped`). The replay of `port-model-with-gpu` runs the
  baseline through exactly that. Frames can also be pushed to the input tracks ahead
  of a step (`reactor_runtime.runner.stepped.StepRequests.push`).
- **Step frames reach the model as RGB, whatever the client sent.** A stepped
  client's video frames, in a request or a push, may arrive encoded (H.264,
  VP8, VP9 or AV1). The runtime decodes them to RGB before the model reads
  them (`reactor_runtime.transport.step_frames.StepFrameGate`,
  `reactor_runtime.transport.step_frames.TrackDecoder.decode`). With
  `WEBRTC_NVDEC=1` on an NVIDIA GPU they decode and turn RGB on the GPU
  (`reactor_runtime.transport.webrtc.config.WebRtcConfig`), up to 2 levels
  per channel away from the CPU's RGB, so a comparison against a baseline
  leaves it off.
- **Step output is lossy for a client that negotiates it.** A client whose
  offer declares encoded step frames gets output video encoded in the codec
  its track's section negotiated
  (`reactor_runtime.transport.webrtc.sdp.ENCODED_STEP_FRAMES`,
  `reactor_runtime.transport.webrtc.peer.WebRTCPeer.step_frame_encodings`,
  `reactor_runtime.transport.step_frames.TrackEncoder`). A replay client
  omits `a=x-reactor-encoded-step-frames`, so its step results stay raw.
- **`process_output()` returns `Output | StepCompleted | None`**
  (`reactor_runtime.ReactorApp.process_output`). Return
  `reactor_runtime.StepCompleted` when a step's report to a step-count session
  should carry more than the frames, or when a requested step answers with
  data: its `data` (bytes, or a dict sent as JSON) reaches the requesting
  client in the step's result, so a model whose output is data alone declares
  no output track. A finished file on disk goes in its `files` as a
  `reactor_runtime.LocalFile`, kept byte for byte; a step with no frames can
  supply its `output.mp4` that way. A `LocalFile` returned here is copied after
  `process_output()` returns, so the file must outlive the method.
- **`reactor_runtime.OutputStream.flush`**: `self.output.flush(hold=True)` drops
  queued frames and keeps the last one on screen instead of cutting to black;
  `flush()` cuts. With `tracks`, only the named output tracks are dropped and
  the rest play on: `self.output.flush(tracks=["main_audio"])` stops the sound
  and keeps the picture already queued.
- **The system client.** A session started with a starting input or a step
  count has one `reactor_runtime.ClientInfo` with `system=True`; it fires
  `@connected` like any client, and nothing sent to it is delivered. Count
  viewers with `not client.system`; a model that only steps when a non-system
  client is present never runs a stepped replay.
- **One hook per kind.** A class has one method per lifecycle hook; a
  subclass extends an inherited hook by overriding the method and calling
  `super()`. A second method marked with the same hook fails when the class is
  defined (`reactor_runtime.ReactorApp`).
- **The runtime's private names are its own.** A subclass that defines a name
  the runtime uses privately, such as `_fail`, fails when the class is defined
  (`reactor_runtime.ReactorApp`). Give a port's helpers names of their own.
- **Every input track takes streams.** A client can push a run of frames with
  a start and an end, such as one utterance, in a streamed session or a
  stepped one; the model reads it frame by frame, tagged with its stream id,
  and an empty frame ends it (`TrackFrames.stream_id` in the wire protocol,
  `proto/reactor_wire/v1/step.proto`). A stream's frames are raw, never
  encoded. This interface is experimental and may change in a minor release.
- **A class can bring its own LiveKit block.** Its `manifest` class attribute
  holds the `livekit` block of `reactor.yaml` that describes the model, and
  the manifest's own block adds to it (`reactor_runtime.ReactorApp.manifest`).
- **A robot policy is a `reactor_runtime.apps.robot.ReactorRobotApp`.** It
  writes `load()` and `generate(obs)`, and turns an `Observation`, the camera
  frames and robot state of one capture joined by their capture stamp, into
  `Actions`; the class runs the readers, the synchronizer, the roles and the
  episodes, in streamed and stepped sessions (`reactor_runtime.apps.robot`).
  This interface is experimental and may change in a minor release.
- **A talking avatar is a `reactor_runtime.apps.avatar.ReactorAvatarApp`.** It
  declares `fps` and `chunk_frames` and writes `generate()`; the class runs
  the rest (`skills/avatar-app`). This interface is experimental and may
  change in a minor release.
- **Session hooks, not connection hooks, for per-session work.**
  `reactor_runtime.session_started` and `reactor_runtime.session_ended` fire
  once per session; `reactor_runtime.disconnected` does not fire when the
  session itself ends (§5).
- **Posted order.** Commands, step requests, pushed input frames and
  lifecycle events are handled one at a time in the order posted, so a handler
  or hook must never wait for a later event — it is queued behind the wait.
  `await self.connected.wait()` inside a hook is the shape this rules out.
- **Refusing.** `reactor_runtime.CommandError` refuses a command;
  `reactor_runtime.ApplicationError` from `process_input()` refuses a step, and
  the loop asks again.
- **Exit status.** A crashed step loop exits the process with status 1; a stop
  that was asked for, and a model that refuses to load, exit 0.
- **A failed load says why on `/events`.** Its `initialization_fail` carries
  the exception's message in `detail.error`, as a crash's `eviction` does
  (`reactor_runtime.core.SessionEvent`); the traceback stays in the log.
- **Managed secrets are in the environment before the model imports.** A
  secret mounted under `/run/secrets` and named in
  `REACTOR_SECRETS_EXPECTED_KEYS` is in `os.environ` by the time the model
  module imports, so read a token with `os.environ`, never from the mount; a
  mount that does not match the list stops startup (`reactor_runtime.secrets`).
- **Step count cap.** A session started with a step count takes at most
  `reactor_runtime.runner.session_start.MAX_STEPS` steps (10,000).
- **Logging** goes through `reactor_runtime.get_logger`, never `print()`.

## 11. Grow it one proven change at a time

This section needs a machine that runs the model. Without one, make each change below its own commit
and put it on the list of decisions that never ran ([`port-additions.md`](port-additions.md) §3).

The model arrives from the streaming refactor already generating one chunk per call. What is
left to change here is smaller but of the same kind: state lifted out of a
function, a dependency replaced, a feature wired through. Each is a change to
the code that produces the output.

- **Prove each restructure bit-identical before building on it.** Run the old
  and new form on the same input and compare: `max|diff| == 0.0`. The same
  kernels on the same data give the same bits; anything else means the
  restructure changed what runs ([`baseline-and-replay.md`](../../port-model-with-gpu/references/baseline-and-replay.md)
  §5.2 helps find where). When the restructure legitimately moves one
  thing — how random numbers are drawn, most often — that move is made in the
  source and becomes the baseline, so the port itself stays bit-identical to
  it; a change to the draw plan here means the baseline is re-recorded
  ([`baseline-and-replay.md`](../../port-model-with-gpu/references/baseline-and-replay.md) §2.0 and §2.2).
- **Add features one at a time, in this order:** into the model half → proved
  by the offline driver on a fixed input → wired into the application half and
  served. A feature that misbehaves in the driver is the feature; reached
  through serving first, the same failure hides behind a transport, a session
  and a client.

## 12. GPU-free tests

`tests/` runs without a GPU, torch or weights, the way
`tests/unit/examples/test_waypoint.py` does: a fake engine stands in for the
vendored model, the workspace directory goes on `sys.path` as the runtime puts
it (`tests/unit/examples/conftest.py`), and the application half is driven
through its hooks. At minimum: the contract assembles, every command validates
and refuses with its documented codes, `reset` and session end clear every session setup input, and a joining client receives the snapshot.

Run them where the runtime is installed.

- **With a GPU node**, run them inside the image.
- **Without one**, run them on the machine you work from, as the schema in §9:

  ```sh
  PYTHONPATH=. uv run --no-project --with "reactor-runtime==<build.runtime_version>" --with pytest \
    python -m pytest -q tests/
  ```

  Add `--with <package>` for what the tests and the application half import (pytest-asyncio, numpy).
  These tests are the only part of the port that runs before the first deploy, so write them
  first and keep them passing.

## Exit criterion

The model directory is complete, and the class keeps `run()` and `submit_command()` unoverridden, so
it can serve a stepped session.

- **With a GPU node:** `tests/` pass inside the image; the schema renders from the image; and the
  server built from the `build:` block starts, warms up and reports ready. The replay then runs the
  baseline through a stepped session.
- **Without one:** `tests/` pass and the schema renders on the machine you work from (§9, §12), and
  the checks in [`before-deploy.md`](before-deploy.md) pass. The first deploy's
  warm-up is the first run of the code.
