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
  import: model:Starter       # the entry point, <file>:<class>: the ReactorApp subclass Starter in model.py.
                              # reactor init writes the template's own class; set your port's file and class.
                              # reactor validate does not check that they exist; read them against the code.
  config: config.yaml         # handed to load() as is.

build:
  runtime_version: "<release>"  # the reactor-runtime release; the only place it is pinned.
  cuda_version: "<version>"     # required for a GPU image; picks the CUDA base image and torch index
  python_requirements: requirements.txt
  system_packages: [git, ffmpeg]  # Debian package names only, no versions
  runtime_env:                  # baked into the image; the model process sees them
    HF_HUB_OFFLINE: "1"         # a hub download the port missed raises at load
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

Keep the file to these three blocks (`model`, `runtime`, `build`); the GPU, instances, regions, variables and
weights go on the environment with the flags above.

## After `reactor init`

`reactor init <org>/<name>` writes a starting workspace. Before the first deploy, set:

| Item | Set it to |
|---|---|
| `build.cuda_version` | uncommented, the version the source's torch build needs |
| `model.py`, `config.yaml` and `weights/` | the starter model (`weights/` holds the `logo.png` it spins); replace them with the port, and delete `weights/` |
| `runtime.weights_path` | removed: it names the weights for a local run, which this flow never does; a deploy takes them from `--weights` |
| the GPU and region | `--gpu` and `--require-regions` from Phase 0, on the first deploy |

Pin the runtime only in `build.runtime_version`. The `requirements.txt` `reactor init` writes says to leave
`reactor-runtime` out.

## Notes

- Run `reactor validate`, and spell keys as the reference does: `model:` uses hyphens (`extra-args`), every other
  block uses underscores (`runtime_version`, `runtime_env`).
- `build.runtime_env` and `--var` both reach the model process. Bake in what never changes (`HF_HUB_OFFLINE`);
  read a switch you may flip (a debug flag, a stuck-chunk bound) from a variable and set it with `--var`.
- A `Dockerfile` in the workspace takes the build over: `base_image`, `cuda_version`, `python_version`,
  `system_packages` stop applying. A port built from `build:` should have none.
