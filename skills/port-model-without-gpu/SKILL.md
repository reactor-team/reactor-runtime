---
name: port-model-without-gpu
description: "Port a research model to Reactor and get it serving on the platform, with the platform as the place the code runs and is tested: for anyone with no GPU, or none like the platform's GPUs. The porting itself (the ReactorApp, the application/model split, commands, weights, chunk streaming, warm-up) is taught by port-model-e2e and read from there; this skill is the loop around it - an account and GPU-allocation check, checks that read the workspace without running it (reactor validate, lint, build size, dependency pins), one `reactor deploy <environment>` that builds remotely and rolls out with the weights (a local folder or a pinned public `hf://` repo), every error read from `reactor environment instances` and `reactor logs`, and a fix. The port writes down every decision it made that never ran (a camera speed, a crop size, the noise order, a swapped attention kernel), so the person who tests the model by hand knows what to check. Every port also logs how long each chunk took, prints where the code is stuck when a chunk runs too long, and logs memory use against its limits, so a stuck chunk, a slow chunk or growing memory shows in `reactor logs`. Covers multi-GPU ports. Use when someone says \"port this model but I have no GPU\", \"build and serve it remotely\", \"port without a local GPU\", or when the porting machine has no CUDA device. For porting and testing on a GPU node of your own, use port-model-e2e; not for speeding up an already-served model. Status: experimental."
---

# Port a model without a local GPU

## This skill or port-model-e2e

| | [`port-model-e2e`](../port-model-e2e/SKILL.md) | `port-model-without-gpu` (this skill) |
|---|---|---|
| You have | a GPU node you can run containers on | no GPU, or none like the platform's |
| The loop | run the source's example as a baseline, port, replay the baseline on the port, serve on the node | read-only checks → `reactor deploy` → read `reactor environment instances` / `reactor logs` → fix |
| Where the code is tested | on your node | on the platform, on the GPU the model will serve on |
| Where it ends | served on the node, with a local play page | an environment of a project on the platform, `ready`, tested by hand from a frontend |

Use this skill when the model is meant to serve on the platform and you have no GPU like its GPUs at hand: no GPU at
all, or a local one of another type or size. Every run happens on the hardware the model will serve on. Use
`port-model-e2e` to port and test on a GPU node of your own. Either way the **porting content comes
from `port-model-e2e`** and [`application-model-isolation`](../application-model-isolation/SKILL.md); this skill
adds only what the remote loop needs ([`references/port-additions.md`](references/port-additions.md)).

> **Status: experimental.** Where this skill says "unverified", no run has confirmed the behaviour yet.

**In:** a model's source repository, pinned to a commit, and **one weights directory** holding every file
the model loads: on the machine you work from, or as one public Hugging Face repo. The machine needs a network
connection and the `reactor` CLI; nothing runs on it, so it needs no GPU, no Docker and no model environment. You also need a Reactor account with
Serve access and a GPU allocation, signed in with `reactor auth login` (or `$REACTOR_API_KEY`).

**Out:** the model running in an environment of its project, `reactor status <env>` `ready`, the serve log
showing the model loaded and a timing line per warm-up chunk, a client session that receives frames, and a person
testing it by hand from a frontend.

Everything that needs a GPU happens on the platform. After the checks before a deploy, the only feedback is what the
platform sends back: the build output, the instance phases, and the serve logs. Keep each one whole.

## Projects and environments in one paragraph

A **project** (`<org>/<name>`, from `model.name` in `reactor.yaml`) holds images, weight sets and environments.
An **environment** (`production` exists from the start; `reactor environment create staging` adds one) owns what
runs: image, weights, GPU type and count, instance count, regions, variables. `reactor deploy <env>` builds the
workspace remotely and writes the environment's next **revision**; `reactor environment update <env>` changes the
image, weights or a setting with no build. An image is named by its digest. `reactor.yaml` describes only the
image (`model.name`, `runtime:`, `build:`); everything that runs it is a setting of the environment
([`references/reactor-yaml.md`](references/reactor-yaml.md)).

Flags of a two-word command (`reactor environment update`) are in https://docs.reactor.inc/deploy/cli-reference/
when its `--help` does not print them.

## What is in this folder

| File | Used in | What it is |
|---|---|---|
| `references/port-additions.md` | Phase 2 | Where each part of the port is taught in `port-model-e2e`, and what the port adds without a GPU: debuggable failures, the list of decisions that never ran, multi-GPU, the required logging (chunk time, where a stuck chunk is stuck, memory) |
| `references/reactor-yaml.md` | Phases 2, 5 | What `reactor.yaml` holds, what the environment holds, and the `reactor init` defaults to change |
| `references/before-deploy.md` | Phase 3 | What can be checked by reading the workspace, before a deploy, and what each check catches; CUDA extensions |
| `references/errors.md` | Phases 5-6 | The rules for reading a failure, and the messages that say something other than what happened |

## Phases

| Phase | What | Exit criterion |
|---|---|---|
| 0 | Account readiness, GPU count, placement | the account has an org slug and an allocation of the GPU type and count per instance |
| 1 | Read the source against the weights directory | every file the code loads is found in the given weights directory |
| 2 | Write the port | a workspace written to `port-model-e2e` Phase 4 plus `port-additions.md` (the required logging and the list of decisions that never ran included), whose model reads only from the weights path; `reactor init` defaults fixed |
| 3 | Checks before a deploy | `references/before-deploy.md`: validate, lint, build size, dependency pins, dry run |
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

**Choose the GPU count by whether the model fits.** Add up, in the serving dtype, the main network, the text
encoder, the VAE, and the caches a rollout grows (KV cache, feature caches). Start with the fewest GPUs that hold that
with room to spare; a source's own command often uses more GPUs than the model needs. Use more than one only when it
does not fit on one, and then split it with the source's own parallel path (`port-additions.md` §4). After the first
deploy, the memory line logged after warm-up shows how close the estimate was.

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
reactor init <org>/<name>     # writes a starting workspace ./<name>/: reactor.yaml, model.py, config.yaml,
                              # requirements.txt, .dockerignore, README.md, weights/logo.png
```

Write the code as `port-model-e2e` Phase 4 teaches it
([`port-on-reactor-app.md`](../port-model-e2e/references/port-on-reactor-app.md), with the streaming refactor first
when the source needs one), following [`references/port-additions.md`](references/port-additions.md) §1 for what
differs without a GPU. Write `reactor.yaml` and change the `reactor init` defaults as `references/reactor-yaml.md`
says.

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

## Phase 3: checks before a deploy

Nothing runs on the machine you work from. Follow `references/before-deploy.md`: `reactor validate`
(reactor.yaml only), `ruff check --select F` (undefined names; it reads the code without running it), the
build-size limits and the dependency pins. `reactor deploy <env> --dry-run` prints the plan and sends no write.
Everything that needs the code to run is found by the first deploy's warm-up.

## Phase 4: choose the weights source

| Weights | Use | Notes |
|---|---|---|
| A public Hugging Face repo | `--weights hf://<org>/<repo>@<sha>` on `reactor deploy` or `reactor environment update` | Uploads nothing. The platform downloads the pinned files at start, in phase `syncing_weights`, which for a large set is most of the start time. `reactor weights push` does not take `hf://` |
| A private or gated repo, or a local folder | `reactor weights push <dir> --tag v1.0.0`, then `--weights v1.0.0` | Content-addressed: files already stored are skipped. Symlinks are refused; resolve them first. `reactor weights list` / `show <tag>` |

An environment keeps its weights across code deploys: pass `--weights` on the first deploy and again only when the
weights change. Weights are cached per machine, so an instance that lands on a machine which already holds the set
skips most of the sync. In the container the runtime reads the set from `$REACTOR_WEIGHTS_PATH` either way.

Weight sets belong to the project: another environment selects the same set by tag or digest
(`reactor environment show <env> -o json` prints the digests). For an `hf://` set, pass the same `hf://…@<sha>`
reference again; whether its digest also works with `--weights` is unverified.

## Phase 5: deploy

```sh
reactor deploy production \
  --gpu NVIDIA_B200x1 --require-regions us-east \
  --weights hf://<org>/<repo>@<sha> \
  --timeout 45m                         # above weights sync + load + warm-up
reactor logs production --follow        # in a second terminal: "model loaded", one timing line per warm-up chunk
```

The first deploy creates the project and runs one instance. `--gpu TYPExN` and `--require-regions` come from
Phase 0; pass them on the first deploy. Use `staging` (`reactor environment create staging` first) when
`production` already serves people. Later deploys keep the GPU, count, regions, variables and weights unless a flag
names them.

`reactor deploy` waits for the rollout. Whether it returns promptly on a load failure is unverified, so watch the
instances as well (`references/errors.md`, rule 6).

## Phase 6: read errors and fix

Apply the rules in `references/errors.md`, fix, and `reactor deploy <env>` again. Remote builds share no layer
cache, so every fix rebuilds every dependency: read the whole traceback and fix everything it implies before
deploying again. Phase 3's checks catch the ones that reading the code can find.

- A configuration switch, a variable, the GPU type or count, the instance count: `reactor environment update` or
  `reactor scale`, no build (`references/errors.md`, the end). Read such switches from the environment.
- While a fix is in flight, `reactor scale <env> --desired 0` or `reactor rollback <env> --to <revision>`: a
  failing instance restarts in a loop and keeps holding its GPU.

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
start to first frame, frames received and their size, frames per second.

Where the SDK differs from its reference pages:

- Reading frames needs `numpy`, which the package does not install.
- The first argument of `track_received` is a Track object, not the track's name, so a handler that compares it
  with `"main_video"` never matches.
- Whole numbers in model messages arrive as floats; a 64-bit seed loses its last digits. Send and log seeds as
  strings if they must replay a run.

Read the serve log's timing lines for the session too: frames per second at the client is the playout rate; the
generate time per chunk says whether the model keeps up.

Then a person tests it by hand from a frontend built on the JS SDK, its controls generated from the served schema as
[`play-page.md`](../port-model-e2e/references/play-page.md) §1 describes.
Before handing a link out, run `reactor status <env>` again: an environment can drop to 0 instances later with no
reason recorded.
