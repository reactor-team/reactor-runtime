---
name: port-model-without-gpu
description: "Port a research model to Reactor and get it serving on the platform, with the platform as the place the code runs and is tested: for anyone with no GPU, or none like the platform's GPUs. The porting itself (the ReactorApp, the application/model split, commands, weights, chunk streaming, warm-up) is taught by port-model-e2e and read from there; this skill is the loop around it - an account and GPU-allocation check, local checks without a GPU (lint, an import test in the built image, a CPU shape smoke run), one `reactor deploy <environment>` with the project + environment CLI (v1.20261124 or later) that builds remotely and rolls out with the weights (a local folder or a pinned public `hf://` repo), every error read from `reactor environment instances` and `reactor logs`, and a fix. The port writes down every decision it made that never ran (a camera speed, a crop size, the noise order, a swapped attention kernel), so the person who tests the model by hand knows what to check. Every port also logs how long each chunk took, prints where the code is stuck when a chunk runs too long, and logs memory use against its limits, so a stuck chunk, a slow chunk or growing memory shows in `reactor logs`. Covers multi-GPU ports. Use when someone says \"port this model but I have no GPU\", \"build and serve it remotely\", \"port without a local GPU\", or when the porting machine has no CUDA device. For porting and testing on a GPU node of your own, use port-model-e2e; not for speeding up an already-served model, and not for the older model + release CLI (`reactor model publish`). Status: experimental."
---

# Port a model without a local GPU

## This skill or port-model-e2e

| | [`port-model-e2e`](../port-model-e2e/SKILL.md) | `port-model-without-gpu` (this skill) |
|---|---|---|
| You have | a GPU node you can run containers on | no GPU, or none like the platform's |
| The loop | run the source's example as a baseline, port, replay the baseline on the port, serve on the node | local static checks → `reactor deploy` → read `reactor environment instances` / `reactor logs` → fix |
| Where the code is tested | on your node | on the platform, on the GPU the model will serve on |
| Where it ends | served on the node, with a local play page | an environment of a project on the platform, `ready`, tested by hand from a frontend |

Use this skill when the model is meant to serve on the platform and you have no GPU like its GPUs at hand: no GPU at
all, or a local one of another type or size. Every run happens on the hardware the model will serve on. Use
`port-model-e2e` to port and test on a GPU node of your own. Either way the **porting content comes
from `port-model-e2e`** and [`application-model-isolation`](../application-model-isolation/SKILL.md); this skill
adds only what the remote loop needs ([`references/port-additions.md`](references/port-additions.md)).

> **Status: experimental.** Written for the project + environment CLI (v1.20261124+). The measured facts
> (timings, failure messages, resource limits) come from ports run on one endpoint with B200 GPUs (multi-GPU on
> RTX 6000 Pro): a 1.3B video model and a 14B variant, each served on its first deploy, the 14B also on 2 GPUs.
> The deploys, build timings and the main failure cases (GPU and host memory, a hung chunk, a hung warm-up, a
> restart) were run on this CLI; the remaining failure cases ran on the previous one and depend on the platform,
> not on the command set. Where this skill says "unverified", no run has confirmed the behaviour yet.

**In:** a model's source repository, pinned to a commit, and **one weights directory** holding every file
the model loads: on the machine you work from, or as one public Hugging Face repo. The machine needs a network
connection and the `reactor` CLI (v1.20261124+), but no GPU. Docker is optional (Phase 3). You also need a Reactor
account with Serve access and a GPU allocation, signed in with `reactor auth login` (or `$REACTOR_API_KEY`).

**Out:** the model running in an environment of its project, `reactor status <env>` `ready`, the serve log
showing the model loaded and a timing line per warm-up chunk, a client session that receives frames, and a person
playing it from a frontend.

Everything that needs a GPU happens on the platform. After the local checks, the only feedback is what the
platform sends back: the build output, the instance phases, and the serve logs. Keep each one whole, and note when
each action started and when its answer arrived.

## The model in one paragraph

A **project** (`<org>/<name>`, from `model.name` in `reactor.yaml`) holds images, weight sets and environments.
An **environment** (`production` exists from the start; `reactor environment create staging` adds one) owns what
runs: image, weights, GPU type and count, instance count, regions, variables. `reactor deploy <env>` builds the
workspace remotely and writes the environment's next **revision**; `reactor environment update <env>` changes the
image, weights or a setting with no build. There is no `model.version` to bump: an image is named by its digest.
`reactor.yaml` describes only the image (`model.name`, `runtime:`, `build:`); its `model.resources` and
`deployment:` blocks are not applied.

In CLI v1.20261124.15, `--help` on a two-word command (`reactor environment update --help`) fails with
`unknown command`; read https://docs.reactor.inc/deploy/cli-reference/ for those flags.

## What is in this folder

| File | Used in | What it is |
|---|---|---|
| `references/port-additions.md` | Phase 2 | Where each part of the port is taught in `port-model-e2e`, and what the port adds without a GPU: debuggable failures, the list of decisions that never ran, multi-GPU facts from remote runs, the required logging (chunk time, where a stuck chunk is stuck, memory) |
| `references/reactor-yaml.md` | Phases 2, 5 | The `reactor.yaml` fields that still apply, the scaffold defaults to change, which settings moved to the environment |
| `references/local-checks.md` | Phase 3 | What can be checked without a GPU, and what each check catches; CUDA extensions |
| `references/errors.md` | Phases 5-6 | Every failure seen so far, resource failures and hangs included: where its message appears, how long it takes, how to fix it; changing an environment without a build |

## Phases

| Phase | What | Exit criterion |
|---|---|---|
| 0 | Account readiness, GPU count, placement | the account has an org slug and an allocation of the GPU type and count per instance |
| 1 | Read the source against the weights directory | every file the code loads is found in the given weights directory |
| 2 | Write the port | a workspace written to `port-model-e2e` Phase 4 plus `port-additions.md` (the required logging and the list of decisions that never ran included), whose model reads only from the weights path; scaffold defaults fixed |
| 3 | Local checks, no GPU | `references/local-checks.md`: validate, lint, import test, CPU shape smoke, build context, dependency pins |
| 4 | Choose the weights source | a pinned `hf://…@<sha>` reference, or a pushed weight set with a tag |
| 5 | Deploy | `reactor status <env>` `ready`, and the serve log shows the model loaded and a timing line per warm-up chunk |
| 6 | Read errors and fix | (only when 5 fails) the same exit as Phase 5 |
| 7 | Session check, then a person tests it by hand | the session check receives frames; a person drives it from a frontend |

## Phase 0: account readiness, GPU count, placement

```sh
reactor auth login                       # or export REACTOR_API_KEY; REACTOR_SERVER picks the endpoint
reactor whoami                           # "Account Slug": the <org> of every project name
```

The GPU allocation is shown only by the Platform API. Send the key as a header from a process substitution, never
in argv:

```sh
auth() { printf 'Authorization: Bearer %s\n' "$REACTOR_API_KEY"; }
S="${REACTOR_SERVER:-https://api.reactor.inc}"
ACCOUNT_ID="$(curl -sS -H @<(auth) "$S/me" | jq -r .account_id)"
curl -sS -H @<(auth) "$S/accounts/$ACCOUNT_ID/accelerators" | jq -c '.accelerators[] | {region, gpu_type, gpu_count, held, available}'
```

- **No org slug** (`Account Slug: not set`). Every project is `<org>/<name>`, and a project create needs the slug.
  Finish the account's Serve setup, or ask Reactor support to set it.
- **No allocation of that GPU type in a region.** Only `GET /accounts/{id}/accelerators` shows the
  account's grants. `reactor gpu list` and `reactor region list` list what the platform supports, not what the
  account holds. `held` counts GPUs your running environments hold, including one you are about to replace.

**Choose the GPU count from memory first.** Add up, in the serving dtype, the main network, the text encoder,
the VAE, and the caches a rollout grows (KV cache, feature caches). Start with the fewest GPUs that hold that with
room to spare. A 14B video model whose source shows only an 8-GPU command served on one B200 (bf16 network 37 GB,
text encoder 11 GB, cache ~23 GB; 77.6 GiB allocated after warm-up).

**Add GPUs for speed when the source has a sequence-parallel path.** The same 14B port on 2 RTX 6000 Pro, reusing
the source's sequence-parallel attention with one rank per GPU, ran a 16-frame chunk in 4.8-5.5 s against
7.4-8.7 s on one: 1.55x. Real time is otherwise a later optimisation; the per-chunk timing line shows where you are.

**Placement.** An account's N GPUs may sit on different machines. A 1xN instance then waits in `pending` with
`waiting_for_capacity` and "No node has N free <GPU> in <region>", indefinitely, while the quota stays held. No
command shows which GPUs share a machine: ask the account owner, or try it and watch for that phase.

## Phase 1: read the source against the weights directory

Inventory the load surface from the code as
[`source-and-weights.md`](../port-model-e2e/references/source-and-weights.md) §2 does, and check that every file is
in the given weights directory, noting its path relative to the directory root: that is the layout the port reads.
The source is not run (no GPU), so that section's example run and §3's staging do not apply. A public Hugging Face
repo is pinned by its commit sha in Phase 4, so the deploy names exact bytes.

## Phase 2: write the port

```sh
reactor init <org>/<name>     # scaffolds ./<name>/: reactor.yaml, model.py, config.yaml, requirements.txt,
                              # .dockerignore, README.md, weights/logo.png
```

Write the code as `port-model-e2e` Phase 4 teaches it
([`port-on-reactor-app.md`](../port-model-e2e/references/port-on-reactor-app.md), with the streaming refactor first
when the source needs one), following [`references/port-additions.md`](references/port-additions.md) §1 for what
differs without a GPU. Write the manifest to `references/reactor-yaml.md` and fix the scaffold defaults there.

Four points decide how short Phases 5 and 6 are:

- The model reads weights only from the root `reactor_runtime.get_weights_path()` returns. No hub download at
  startup.
- `load()` warms up at the largest input size, so a per-chunk bug or a GPU memory shortfall fails at deploy, not in
  a user's session.
- Shape asserts at module boundaries, with the shapes in the message (`port-additions.md` §2).
- **Required logging** (`port-additions.md` §5), because the platform reports none of it: how long each chunk took;
  a timer around each chunk that prints the stack (the line the code is stuck on) when the chunk runs too long
  (inside every rank on multi-GPU); and memory use (GPU, host memory against the container limit, `/dev/shm`).

Write down every decision the port made that never ran (`port-additions.md` §3), so the person who tests the model
by hand knows what to check.

## Phase 3: local checks, no GPU

Follow `references/local-checks.md`. In short: `reactor validate` (reactor.yaml only), `ruff check --select F`
(undefined names), an import test inside the image `reactor build` makes when Docker is available, a CPU smoke run
of the shape code with small random tensors, the build-context limits, and the dependency pins. Prefer a prebuilt
wheel for CUDA extensions such as flash-attn. `reactor deploy <env> --dry-run` prints the plan and sends no write.

## Phase 4: choose the weights source

| Weights | Use | Notes |
|---|---|---|
| A public Hugging Face repo | `--weights hf://<org>/<repo>@<sha>` on `reactor deploy` or `reactor environment update` | Uploads nothing. The platform downloads the pinned files at start, in phase `syncing_weights`: 86 GB took about 10 min of a 13.5-min start. `reactor weights push` does not take `hf://` |
| A private or gated repo, or a local folder | `reactor weights push <dir> --tag v1.0.0`, then `--weights v1.0.0` | Content-addressed: files already stored are skipped. Symlinks are refused; resolve them first. `reactor weights list` / `show <tag>` |

An environment keeps its weights across code deploys: pass `--weights` on the first deploy and again only when the
weights change. Weights are cached per machine, so an instance that lands on a machine which already holds the set
skips most of the sync. In the container the runtime reads the set from `$REACTOR_WEIGHTS_PATH` either way.

Weight sets belong to the project, so there is nothing to copy between releases: another environment selects the
same set by tag or digest (`reactor environment show <env> -o json` prints the digests). For an `hf://` set, pass the
same `hf://…@<sha>` reference again; whether its digest also works with `--weights` is unverified.

## Phase 5: deploy

```sh
reactor deploy production \
  --gpu NVIDIA_B200x1 --require-regions us-east \
  --weights hf://<org>/<repo>@<sha> \
  --timeout 45m                         # above weights sync + load + warm-up
reactor logs production --follow        # in a second terminal: "model loaded", one timing line per warm-up chunk
```

The first deploy creates the project and runs one instance. `--gpu TYPExN` and `--require-regions` come from
Phase 0; a new project does not take the GPU from `reactor.yaml`. Use `staging` (`reactor environment create
staging` first) when `production` already serves people. Later deploys keep the GPU, count, regions, variables and
weights unless a flag names them.

`reactor deploy` waits for the rollout. Whether it returns promptly on a load failure is unverified, so watch the
instances as well (`references/errors.md`, Watching instances). A failed start showed about 2-3 min after the
image was ready, as phase `failed` with REASON `load_failed`. Two states never end on their own: `loading` past
your warm-up time (no startup timeout exists; read the stack the stuck-chunk timer prints) and `pending` with
`waiting_for_capacity`.

## Phase 6: read errors and fix

Find the row in `references/errors.md`, read the message where it says, fix, and `reactor deploy <env>` again.

**One fix loop takes about 13-14 min:** about 10 min of remote build, about 1 min of promotion, then 2-3 min from
the image to the error. Remote
builds share no layer cache, so a one-line fix reinstalls every dependency. Read the whole traceback and fix
everything it implies before rebuilding. Phase 3's import test and smoke run catch a whole class of these for free.

- A configuration switch, a variable, the GPU type or count, the instance count: `reactor environment update` or
  `reactor scale`, no build (`references/errors.md`, the end). Read such switches from the environment.
- While a fix is in flight, `reactor scale <env> --desired 0` or `reactor rollback <env> --to <revision>`: a
  failing instance restarts in a loop and keeps holding its GPU.

For every log you act on, record the command, when the action started and when the log arrived, whether the
log alone said what was wrong and where, and what you had to guess.

## Phase 7: session check, then a person tests it by hand

A client needs a short-lived session token scoped to the model, minted with the API key (sent as a header, as in
Phase 0). `<org>/<name>` is production; `<org>/<name>:<environment>` names another environment:

```sh
curl -sS -X POST "$S/tokens" -H @<(auth) -H 'Content-Type: application/json' -d '{
  "expires_after": 1800,
  "authorization_details": [{"type": "session",
    "resources": {"models": {"match": ["<org>/<name>"]}},
    "constraints": {"max_sessions": 2, "max_session_duration_seconds": 1800}}]}' | jq -r .jwt
```

Write the client for the model's own commands with the public Python SDK (`pip install reactor-sdk numpy`): connect
with the token, upload the first-frame input if the model takes one, send the source's example inputs, record the
video track for a fixed time after the first frame, and keep every message the model sends. Record: connect time,
start to first frame, frames received and their size, frames per second. A working 1.3B video model on one B200
connected in about 2 s and sent its first frame about 1 s after `start`.

Where the SDK differs from its reference pages (measured with reactor-sdk 1.15.0):

- Reading frames needs `numpy`, which the package does not install.
- The first argument of `track_received` is a Track object (it printed as `<Track 'main_video' video recvonly>`), not
  the track's name, so a handler that compares it with `"main_video"` never matches.
- Whole numbers in model messages arrive as floats; a 64-bit seed loses its last digits. Send and log seeds as
  strings if they must replay a run.

Read the serve log's timing lines for the session too: frames per second at the client is the playout rate; the
generate time per chunk says whether the model keeps up.

Then a person tests it by hand from a frontend built on the JS SDK, its controls generated from the served schema as
[`play-page.md`](../port-model-e2e/references/play-page.md) §1 describes.
Before handing a link out, run `reactor status <env>` again: a deployed model was once found at 0 instances two
days later with no reason recorded.
