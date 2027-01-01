---
name: port-model
description: "Port a research model to Reactor and get it serving on the platform. Use when someone says \"port this model\", \"bring this model to Reactor\", \"deploy this research repo on Reactor\", or \"port without a local GPU\". This is the default way to port a model: the code is built, run and tested on Reactor, on the GPU the model will serve on, so the machine you work from needs only the `reactor` CLI and a network connection (no GPU, no Docker). Written for video models that generate chunk by chunk; a robot policy takes the path in references/robot-policy.md. Teaches the port itself (the ReactorApp, the application/model split, the command standard, weights, chunk streaming, warm-up) and the loop around it: an account and GPU-allocation check, checks that need no GPU (the schema and the GPU-free tests on CPU, reactor validate, lint, build size, dependency pins), one `reactor deploy <environment>` that builds remotely and rolls out with the weights (a local folder or a pinned public `hf://` repo), every error read from `reactor environment instances` and `reactor logs`, and a fix. The port writes down every decision it made that never ran (a camera speed, a crop size, the noise order), so the person who tests the model by hand knows what to check. The runtime logs how long each session step took when `REACTOR_LOG_LEVEL=DEBUG`; every port also logs each warm-up chunk's time, prints where the code is stuck when a chunk runs too long, and logs memory use against its limits, so a stuck chunk, a slow chunk or growing memory shows in `reactor logs`. Covers multi-GPU ports. Only when the person says they have a GPU node that runs containers, and asks for the port to be made or proven there, use port-model-with-gpu; not for speeding up an already-served model."
---

# Port a model to Reactor

## This skill or port-model-with-gpu

Use this skill unless the person has a GPU node of their own and wants the port proven against the source.

| | `port-model` (this skill) | [`port-model-with-gpu`](../port-model-with-gpu/SKILL.md) |
|---|---|---|
| You have | the `reactor` CLI and a Reactor account; no GPU and no Docker | a GPU node you can run containers on, with a free device that holds the model |
| The loop | read-only checks → `reactor deploy` → read `reactor environment instances` / `reactor logs` → fix | run the source's example as a baseline, port, replay the baseline on the port, serve on the node |
| Where the code is tested | on the platform, on the GPU the model will serve on | on your node |
| What it shows | the port loads, warms up and serves; a person judges the output by hand | the port's output equals the source's, step by step |
| Where it ends | an environment of a project on the platform, `ready`, tested by hand from a frontend | served on the node, with a local play page; this skill's Phases 3 to 7 then deploy it |

Every run happens on the hardware the model will serve on. A local GPU of another type or size than the
platform's is no reason to leave this skill. Choose `port-model-with-gpu` only when the person says they have a
GPU node and asks for the port to be made or proven there. A GPU that you find on the machine yourself is not
such a request. Never ask the person to get a GPU.

The port is written the same way in both skills. This folder holds how:
[`references/port-on-reactor-app.md`](references/port-on-reactor-app.md),
[`references/streaming-refactor.md`](references/streaming-refactor.md), the command standard in
[`patterns/`](patterns/README.md), and [`application-model-isolation`](../application-model-isolation/SKILL.md).
[`references/port-additions.md`](references/port-additions.md) holds what the remote loop adds.

## What this skill covers

Video models that generate chunk by chunk, of three kinds:

- **Prompt-driven streams**: text, optionally a first frame; the prompt can change mid-stream.
- **Action-driven world models**: text and a first frame, then actions applied chunk by chunk.
- **Video-to-video**: a video comes in, and each output chunk rewrites the matching input chunk.

A model that is bidirectional over a whole clip (every frame attends to every other) cannot become a chunk
stream: stop and report it, with the evidence in its code.

A robot policy (camera frames and robot state in, action chunks out) is not a video stream. Port it with
[`references/robot-policy.md`](references/robot-policy.md): it keeps this skill's account, weights, deploy and error
phases, and replaces the streaming refactor, the command patterns and the session check with the policy guide in
the docs. Read it before Phase 1.

For other kinds of model the phases still apply, but the porting files are written for video, and the report
says so.

**In:** a source repository or a link to the paper or project. [Find the release](references/model-facts.md#find-the-release)
and pin the source commit. Identify the files that make up **one weights directory**, on the machine
you work from or in one public Hugging Face repo (Phase 4 covers multiple sources and gated files).
You need the `reactor` CLI, a network connection and a Reactor account with Serve access and a GPU
allocation, signed in with `reactor auth login` (or `$REACTOR_API_KEY`).

**Out:** the model running in an environment of its project, `reactor status <env>` `ready`, the serve log
showing the model loaded and a timing line per warm-up chunk, a client session that receives frames, and a person
testing it by hand from a frontend.

Everything that needs a GPU happens on the platform. After the checks before a deploy, the only feedback is what the
platform sends back: the build output, the instance phases, and the serve logs. Keep each one whole.

## The mental model: concepts and their commands

An account owns projects. A project stores images and weight sets and contains environments. Every change to an
environment creates a revision, which fixes the image, the weights, the GPU type and count, the instance count, the
regions and the variables. The platform runs instances from the current revision, and a client opens a session on
an instance. Images and weight sets are only stored; environment → revision → instance is the chain that runs and
holds GPUs. The workspace (the local folder with `reactor.yaml`) only builds images.

```
Account ──owns──▶ Project ──stores──▶ Image ◀──builds── Workspace (local folder + reactor.yaml)
   │                 ├──stores──▶ Weight set
   │                 └──contains─▶ Environment ──each change creates──▶ Revision
   │                                                                     │ uses Image + Weight set
 is granted                                                              ▼ runs N
GPU allocation ┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄ caps ┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄▶ Instance ──serves──▶ Session ◀──opens── Client
```

| Concept | What it is | Commands |
|---|---|---|
| Account | your login; its org slug is the `<org>` of every project name | `auth login`, `auth logout`, `whoami` |
| GPU allocation | GPUs per region and type that the account may use, shared by all its environments | `gpu list` lists the account's grants and what is in use; `region list` lists the regions the platform offers |
| Project | one model, `<org>/<name>`; stores images and weight sets, contains environments | `project create`, `list`, `show`, `delete`; `-p <org>/<name>` on any command |
| Workspace | the local model folder; `reactor.yaml` describes the image (`model.name`, `runtime:`, `build:`) | `init`, `validate`, `run`, `doctor` |
| Image | a built container image, named by its digest; a tag names a version | `build`, `image push`, `list`, `show`, `tag` |
| Weight set | the model's weight files, named by digest; or a pinned `hf://<org>/<repo>@<sha>` | `weights push`, `list`, `show`, `tag` |
| Environment | what runs: `production` exists from the start; `environment create staging` adds one | `environment create`, `list`, `show`, `delete`, `access` |
| Revision | one state of an environment: image, weights, GPU × count, instance count, regions, variables | `deploy` (build + new revision), `environment update` (no build), `scale`, `rollback`, `environment history` |
| Instance | one container on the GPUs, with a phase (`pending` → … → `ready` → `in_session`) | `status`, `environment instances`, `restart`, `logs --instance <id>` |
| Session | one client connection to an instance | `logs --session <id>`; a client opens it with the SDK and a token for `<org>/<name>` (production) or `<org>/<name>:<env>` |

Every command and its flags: https://docs.reactor.inc/deploy/cli-reference/.

## What is in this folder

| File | Used in | What it is |
|---|---|---|
| `references/model-facts.md` | Start, Phases 1 and 7 | Match a paper to its release, report the model's limits and carry examples into the client test |
| `references/port-on-reactor-app.md` | Phase 2 | How a research repo becomes a `ReactorApp`: the source pinned whole, every argument classified, weights, multi-GPU, where encoding happens, warm-up, refusals, descriptions, the manifest, the runtime facts a port relies on |
| `references/streaming-refactor.md` | Phase 2 | How a source that plans a whole video at once becomes one chunk per step, and how to find the length limit |
| `patterns/` | Phase 2 | The command standard: one lifecycle, one set of events and one command per concept, with a page per modality (text, image, video, movement, pointer) |
| `references/robot-policy.md` | All phases | For a robot policy only: which phases stay, which are replaced, and the contract to write down first |
| `references/weights.md` | Phases 1, 2 | How to inventory every file the code loads, and how to make every load read from the weights root |
| `references/port-additions.md` | Phase 2 | Where each part of the port is taught, and what the port adds when nothing runs locally: debuggable failures, the list of decisions that never ran, multi-GPU, the required logging (chunk time, where a stuck chunk is stuck, memory) |
| `references/reactor-yaml.md` | Phases 2, 5 | What `reactor.yaml` holds, what the environment holds, and the `reactor init` defaults to change |
| `references/before-deploy.md` | Phase 3 | What can be checked by reading the workspace, before a deploy, and what each check catches |
| `references/errors.md` | Phases 5-6 | The rules for reading a failure, and common failures with their fixes |
| `references/checklist.md` | Phase 7 | What a served model must do beyond serving: pay one-time costs before ready, do only needed work, start every session clean, fail visibly |

## Phases

| Phase | What | Exit criterion |
|---|---|---|
| 0 | Account readiness, GPU count, placement | the account has an org slug and an allocation of the GPU type and count per instance |
| 1 | Read the source against the weights directory | every file the code loads is accounted for under one weights root. For video, the person has the facts table, a list of requested features missing from the release and an example per supported interaction |
| 2 | Write the port | a workspace written to `port-on-reactor-app.md` plus `port-additions.md` (the required logging and the list of decisions that never ran included), whose model reads only from the weights path; `reactor init` defaults fixed |
| 3 | Checks before a deploy | `references/before-deploy.md`: the schema and the GPU-free tests on CPU, validate, lint, build size, dependency pins, dry run |
| 4 | Choose the weights source | a pinned `hf://…@<sha>` reference, or a pushed weight set with a tag |
| 5 | Deploy | `reactor status <env>` `ready`, and the serve log shows the model loaded and a timing line per warm-up chunk |
| 6 | Read errors and fix | (only when 5 fails) the same exit as Phase 5 |
| 7 | Session check, then a person tests it by hand | the client receives frames, a person tries the examples in the test frontend and the workspace README records each observed result and any untested changes |

## Phase 0: account readiness, GPU count, placement

```sh
reactor auth login                       # or export REACTOR_API_KEY; REACTOR_SERVER picks the endpoint
reactor whoami                           # "Account Slug": the <org> of every project name
```

Read the account's GPU allocation with the CLI. It uses the login, so this phase needs no API key:

```sh
reactor gpu list --json | jq -c '.allocations[] | {region, gpu_type, gpu_count, held, available}'
```

Phase 7's token request is the one call that reads an API key from the shell, as `REACTOR_API_KEY`. `reactor auth
login` keeps its key in the system keychain, where the shell cannot read it. Ask the person for an exported API key
now, so the port does not stop for it at the end; on a host without a keychain, login writes the key to
`~/.reactor/env`, and `source ~/.reactor/env` exports it.

- **No org slug** (`Account Slug: not set`). Every project is `<org>/<name>`, and a project create needs the slug.
  Finish the account's Serve setup, or ask Reactor support to set it.
- **No allocation of that GPU type in a region.** `reactor gpu list` lists the account's grants per region and GPU type (`gpu_count` is the
  limit); `reactor region list` lists the regions the platform offers. `held` counts GPUs your running environments hold, including one you are about to replace.
  An agent connected to [Reactor MCP](https://docs.reactor.inc/resources/mcp-server) reads the same GPU capacity
  there.
- **A deploy or session refused with 402, 403, 409 or 429** is a missing grant, quota or balance on the account, not
  a bug in the port: do not change code or retry in a loop. https://www.reactor.inc/agents/serve/access lists each
  refusal's response and what unblocks it.

**Choose the GPU count by whether the model fits.** Add up, in the serving dtype, the main network, the text
encoder, the VAE, and the caches a rollout grows (KV cache, feature caches). Start with the fewest GPUs that hold that
with room to spare; a source's own command often uses more GPUs than the model needs. Use more than one only when it
does not fit on one (multi-GPU: `port-additions.md` §4). This number is the port's `world_size` and the
environment's GPU count; it changes only by a new decision, never to match the GPUs available. After the first
deploy, the memory line logged after warm-up shows how close the estimate was.

**Placement.** An instance with N GPUs runs on one machine with N free GPUs of that type. If it stays in `pending`
with `waiting_for_capacity`, use fewer GPUs per instance or another GPU type, or ask the account owner where the
account's GPUs are.

## Phase 1: read the source against the weights directory

For video, send the [model facts](references/model-facts.md) before any build or weight transfer.
Include the requested features missing from the release and one example per supported interaction
for Phase 7. Continue without waiting for a reply. If a required file, permission or decision is
missing, ask for it and pause only the affected work.

Inventory every file the code loads as [`weights.md`](references/weights.md) §1 does. Check the local
directory or the pinned file listings for each source and record every path relative to the single
weights root the port will read. This phase runs no inference and downloads no weights. Use the same
revisions in Phase 4.

## Phase 2: write the port

```sh
reactor init <org>/<name>     # writes a starting workspace ./<name>/: reactor.yaml, model.py, config.yaml,
                              # requirements.txt, .dockerignore, README.md, weights/logo.png
```

Write the code as [`port-on-reactor-app.md`](references/port-on-reactor-app.md) teaches it, with the streaming
refactor first when the source needs one ([`streaming-refactor.md`](references/streaming-refactor.md)). Follow
[`references/port-additions.md`](references/port-additions.md) §1 for what takes the place of each local run.
Write `reactor.yaml` and change the `reactor init` defaults as `references/reactor-yaml.md`
says.

Four points decide how short Phases 5 and 6 are:

- The model reads weights only from the root `reactor_runtime.get_weights_path()` returns. No hub download at
  startup.
- `load()` warms up at the largest input size, so a per-chunk bug or a GPU memory shortfall fails at deploy, not in
  a user's session.
- Shape asserts at module boundaries, with the shapes in the message (`port-additions.md` §2).
- **Required logging** (`port-additions.md` §5): how long each warm-up chunk took (the runtime logs each session
  step's time at DEBUG); a timer around each chunk that prints the stack (the line the code is stuck on) when the chunk runs too long
  (inside every rank on multi-GPU); and memory use (GPU, host memory against the container limit, `/dev/shm`).

Copy the Phase 1 facts, missing features and examples into the workspace README. List the decisions
that never ran (`port-additions.md` §3) alongside them so the person testing the model knows what to check.

## Phase 3: checks before a deploy

The model does not run on the machine you work from, but the application half does. Follow
`references/before-deploy.md`: the schema render and the GPU-free tests on CPU, `reactor validate`
(reactor.yaml only), `ruff check --select F` (undefined names; it reads the code without running it), the
build-size limits and the dependency pins. `reactor deploy <env> --dry-run` packs the build context, checks its size limits, prints the plan and sends no write; run it with the flags of Phase 5, once Phase 4 has chosen the weights.
Everything that needs the model to run is found by the first deploy's warm-up.

## Phase 4: choose the weights source

| Weights | Use | Notes |
|---|---|---|
| A public Hugging Face repo | `--weights hf://<org>/<repo>@<sha>` on `reactor deploy` or `reactor environment update` | Uploads nothing. The platform downloads the pinned files at start, in phase `syncing_weights`, which for a large set is most of the start time. `reactor weights push` does not take `hf://` |
| Several repos (a text encoder or VAE in a second repo), or a private or gated repo | Download every file at a pinned revision into one folder, in the layout the config reads, then push it as the row below | The one case that needs disk on the machine you work from, for the size of the set. `hf://` takes one public repo |
| A private or gated repo, or a local folder | `reactor weights push <dir> --tag v1.0.0`, then `--weights v1.0.0` | Content-addressed: files already stored are skipped. Symlinks are refused; resolve them first. `reactor weights list` / `show <tag>` |

An environment keeps its weights across code deploys: pass `--weights` on the first deploy and again only when the
weights change. Weights are cached per machine, so an instance that lands on a machine which already holds the set
skips most of the sync. In the container the runtime reads the set from `$REACTOR_WEIGHTS_PATH` either way.

Weight sets belong to the project: another environment selects the same set by tag or digest
(`reactor environment show <env> -o json` prints the digests). For an `hf://` set, pass the same `hf://…@<sha>`
reference again.

## Phase 5: deploy

```sh
reactor deploy production \
  --gpu NVIDIA_B200x1 --require-regions us-east \
  --weights hf://<org>/<repo>@<sha> \
  --var REACTOR_LOG_LEVEL=DEBUG \
  --timeout 45m                         # above weights sync + load + warm-up
reactor logs production --follow        # while the deploy runs: "model loaded", one timing line per warm-up chunk
```

The first deploy creates the project and runs one instance. `--gpu TYPExN` and `--require-regions` come from
Phase 0; pass them on the first deploy. Use `staging` (`reactor environment create staging` first) when
`production` already serves people. Later deploys keep the GPU, count, regions, variables and weights unless a flag
names them.

`reactor deploy` waits for the rollout, which can be most of an hour. Run it in the background, or pass `--no-wait`,
and watch the instances and the log while it runs (`references/errors.md`, rule 5).

## Phase 6: read errors and fix

Apply the rules in `references/errors.md`, fix, and `reactor deploy <env>` again. Each deploy builds the
image, so read the whole traceback and fix everything it implies before deploying again. Phase 3's checks catch the ones that reading the code can find.

- A configuration switch, a variable, the GPU type or count, the instance count: `reactor environment update` or
  `reactor scale`, no build (`references/errors.md`, the end). Read such switches from the environment.
- While a fix is in flight, `reactor scale <env> --desired 0` or `reactor rollback <env> --to <revision>`, so the
  GPU is free for other work.
- To check a fix against the code before it, run each as its own environment of the project (`reactor environment
  create <name>`), on the same weight set (`--weights <tag>`), GPU and region, and drive both with the same client and
  inputs: the two then differ only in code, and a client reaches each as `<org>/<name>:<environment>`.

## Phase 7: session check, then a person tests it by hand

Write the Python test client below as `session_check.py`. Have it take the model name as its first
argument and read the token from standard input. On a trusted server, [mint a session token](https://docs.reactor.inc/platform-api/authentication)
and start the client in the same shell. Use the same target in `models.match` and the client.
`<org>/<name>` opens production only. For another environment use `<org>/<name>:<environment>`.
Keep both credentials out of logs and reports.

```bash
(
  set +x
  set -euo pipefail
  : "${REACTOR_API_KEY:?export an API key: the Platform API calls do not read the CLI login}"
  target='your-org/your-model:staging'  # use the name deployed in Phase 5
  request=$(jq -cn --arg model "$target" '{
    expires_after: 1800,
    authorization_details: [{type: "session",
      resources: {models: {match: [$model]}},
      constraints: {max_sessions: 2, max_session_duration_seconds: 1800}}]}')
  response=$(curl --fail-with-body -sS "${REACTOR_SERVER:-https://api.reactor.inc}/tokens" \
    -H @<(printf 'Authorization: Bearer %s\n' "$REACTOR_API_KEY") \
    -H 'Content-Type: application/json' -d "$request") || {
    curl_status=$?
    if [ "$curl_status" -eq 22 ]; then printf '%s\n' "$response" >&2; fi
    exit "$curl_status"
  }
  unset REACTOR_API_KEY
  session_jwt=$(printf '%s' "$response" | jq -er '.jwt | select(type == "string" and length > 0)')
  printf '%s' "$session_jwt" | python session_check.py "$target"
)
```

Write the client for the model's own commands with the public Python SDK (`pip install "reactor-sdk[numpy]"`): connect
with the token, upload the first-frame input if the model takes one, send the source's example inputs, record the
video track for a fixed time after the first frame, and keep every message the model sends. Record: connect time,
start to first frame, frames received and their size, frames per second.

In the client:

- `track_received` receives the Track object; pick the video track by `track.name`.
- Send and log seeds as strings, so a 64-bit seed replays exactly.

With the same client, repeat on the deployed model what the workspace tests checked with a fake engine
([`port-on-reactor-app.md`](references/port-on-reactor-app.md) §12): one command with a valid and an invalid value,
`reset`, and the snapshot a second client receives.

Read the runtime's per-step timing for the session too, which `REACTOR_LOG_LEVEL=DEBUG` from the Phase 5 deploy
logs (setting the variable later replaces the running instances, so it costs a second weights sync and warm-up)
([`port-additions.md`](references/port-additions.md) §5): frames per second at
the client is the playout rate; the generate time per step says whether the model keeps up.

As the porting agent, build the test frontend for the same target using the
[`reactor-sdk` skill](https://github.com/reactor-team/skills/blob/main/skills/reactor-sdk/SKILL.md)
and [JS SDK guide](https://docs.reactor.inc/sdk-reference/using-the-sdk). Keep the API key on the
server. Expose each command and field using the served schema's names and value sets. Have a person
try the [examples in order](references/model-facts.md#hand-the-examples-to-the-app-builder).
Record the session measurements and what they saw and heard for each example in the workspace
README. Until they test it, mark the playback result **untested**.

Hold the served model to [`checklist.md`](references/checklist.md) with the session client and the serve log.
Put any check that cannot run this way on the list of decisions that never ran.
Before handing a link out, run `reactor status <env>` again to confirm its instances are ready.
