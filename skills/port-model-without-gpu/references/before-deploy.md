# Checks before a deploy

Nothing in the port runs on the machine you work from: every build and every run happens on the platform. What can
be checked before a deploy is what can be read without running the model. Each check below removes a class of
failure that would otherwise cost a whole deploy.

| Check | Catches | Does not catch |
|---|---|---|
| `reactor validate` | reactor.yaml schema and structure, offline | anything in Python, including the `runtime.import` names |
| `ruff check --select F` (reads the code, runs none of it) | syntax errors, undefined names (F821), unused or missing imports, a name used before assignment | a module missing from the image, shape errors |
| Dependency pins against the runtime's | a pin that will fail the remote build's resolution | |
| `reactor deploy <env> --dry-run` | project resolution, the GPU, region and weights flags as the CLI reads them, and the build context against the remote build's size limits | whether capacity is free |

Everything else (an import error, a shape mismatch, GPU memory, numerics) is found by the first deploy: `load()`
warms up at the largest input size, so a bug in the per-chunk code fails there with its traceback
(`port-additions.md` §2).

## Lint

```sh
ruff check --select F .            # or: python -m pyflakes .
```

Exclude the vendored repo's unused files if they are noisy, but keep every file the model imports. Lint
covers every branch, including those the warm-up does not run.

## Build context

The remote build takes a workspace within its size limits (number of files, size per file, total size); `--dry-run`
reports a file or a count past them. Put large non-code files of a vendored repo (papers, demo videos,
notebooks) and the weights in `.dockerignore`.

## Dependency pins

A pin in the source that conflicts with the runtime's own requirements fails the build (for example a source pin
`numpy<2` against a runtime that needs a newer numpy). Resolve it before deploying: drop or relax the source pin,
and put the change on the list of decisions that never ran (`port-additions.md` §3). `requirements.txt` never lists
`reactor-runtime`.
