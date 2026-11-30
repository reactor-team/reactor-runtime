# reactor.yaml and the environment: what goes where

The full reference is https://docs.reactor.inc/deploy/platform/reactor-yaml. `reactor.yaml` describes **the image
only**: the project name, the runtime entry point and the build. Everything that runs the image (GPU, instance
count, regions, variables, weights) is a setting of an environment, set with `reactor deploy`,
`reactor environment update` and `reactor scale` flags.

## A commented example

```yaml
$schema: reactor/v2

model:
  name: acme/video-world      # <org>/<name>: the project. <org> is the Account Slug from reactor whoami.

runtime:
  import: app:App             # module:Class of the ReactorApp subclass. reactor validate does not
                              # check it; a wrong value fails only when the container starts.
  config: config.yaml         # handed to load(); the runtime parses nothing in it.

build:
  runtime_version: "<release>"  # the reactor-runtime release; the only place it is pinned.
  cuda_version: "<version>"     # required for a GPU image; picks the CUDA base image and torch index
  python_requirements: requirements.txt
  system_packages: [git, ffmpeg]  # Debian package names only, no versions
  runtime_env:                  # baked into the image; the model process sees them
    HF_HUB_OFFLINE: "1"         # a missed hub download fails loudly instead of downloading
    TRANSFORMERS_OFFLINE: "1"
```

## What the environment holds

| Setting | Set it with |
|---|---|
| GPU type and count per instance | `--gpu NVIDIA_B200x1` on `deploy` / `environment update`. Pass it on the first deploy |
| Instance count | `--desired N` on `deploy` / `scale` / `environment update`; `0` stops every instance |
| Regions | `--require-regions us-east` (only these) or `--prefer-regions` (these first) |
| Weights | `--weights` with a tag, a digest, a local directory or `hf://…@<sha>`; `none` clears them |
| Variables | `--var KEY=VALUE` / `--unset KEY`, no build; `--secret NAME` for credentials |
| Image | `reactor deploy` builds one; `--image <tag|digest>` on `environment update` selects one already pushed |

Host CPU and memory are set by Reactor, not by you. The model's memory line (`port-additions.md` §5) shows the
container's host-memory limit; ask Reactor if the model needs more.

**Keys the deploy ignores.** The parser accepts `model.resources`, `model.version`, a `deployment:` block,
`model.description`, `model.public` and `model.display-name` without an error, and drops unknown keys silently.
None of them reaches a deploy: a GPU written in `model.resources` is not the GPU the instance gets. Keep them out of
the file, and set the environment with the flags above.

## Change these `reactor init` defaults

`reactor init <org>/<name>` writes a starting workspace. Four of its defaults break a port if left:

| `reactor init` writes | What it does if left | Set it to |
|---|---|---|
| `runtime.weights_path: ./weights` and a `weights/logo.png` | `--weights ./weights` would push the logo as the weights | delete `weights/` and the `weights_path` line; a deploy takes the weights from `--weights` |
| a `build.runtime_version` that may be older than the current release | the image installs that older runtime | the current release from https://docs.reactor.inc/deploy/development/changelog |
| `cuda_version` commented out | a CPU image: torch without CUDA | uncomment and set the version the source's torch build needs |
| no region, no GPU | a first deploy without `--gpu` may run on another accelerator or the CPU | `--gpu` and `--require-regions` from Phase 0, on the first deploy |

Pin the runtime only in `build.runtime_version`. The `requirements.txt` `reactor init` writes says to leave
`reactor-runtime` out, and its `.dockerignore` already excludes `weights/`.

## Gotchas

- Run `reactor validate` and compare spellings: `model:` uses hyphens (`extra-args`), every other block uses
  underscores (`runtime_version`, `runtime_env`). A misspelled key is dropped with no error.
- `build.runtime_env` and `--var` both reach the model process. Bake in what never changes (`HF_HUB_OFFLINE`);
  read a switch you may flip (a debug flag, a stuck-chunk bound) from a variable and set it with `--var`.
- A `Dockerfile` in the workspace takes the build over: `base_image`, `cuda_version`, `python_version`,
  `system_packages` stop applying. A port built from `build:` should have none.
