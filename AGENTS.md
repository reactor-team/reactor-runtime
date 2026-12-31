# Agent instructions for reactor-runtime

This repository is the open-source Reactor Runtime, published under Apache 2.0.
Everything in it — code, comments, docs, commit messages, PR descriptions — is
public. These rules are non-negotiable.

## This repo is public: no private-system references

Treat any private, internal infrastructure or non-public services as if they
do not exist. Do not name them, link to them, depend on them, or write code
that assumes them. Rely only on publicly available tooling and artifacts. The
audience is an outside developer with no insider context.

In scope: this package's own APIs, its protocol, and the public-facing product
surface. If a piece of functionality depends on something private, it does not
belong in this repo.

Bad: "The Redis runner connects to the Coordinator over gRPC."
Good: "Production runners are distributed separately as packages built on top
of this runtime."

## README

`README.md` is the project's front page for an outside developer. It keeps
this structure, in this order: banner, one-line pitch with doc links,
introduction, Highlights, How it works, Install, Learn more, Development,
License. Edits refine sections in place; do not reorder, drop, or duplicate
them.

- Install is through the `reactor` CLI and Docker only. Never add a
  `pip install reactor-runtime` path or any other direct-package install;
  the package is consumed inside the image the CLI builds.
- Documentation links point at the public docs site, https://docs.reactor.inc —
  the model-authoring (runtime) pages under `https://docs.reactor.inc/deploy`.
- The README introduces the runtime: what it is, what it can do, and how to
  start. It names features; it does not document them. Limits, defaults, error
  codes, edge cases, and per-transport behaviour are not README material.
- Most changes leave the README alone: a fix, a new option, a new limit, a new
  error code, a refactor, a new test. Change it when a main feature lands, with
  one Highlights bullet or one short paragraph and at most one example, or when
  something it already says becomes wrong.
- The code is the reference. A change that adds or changes behaviour documents
  it in the docstring of the symbol, route, or model that owns it, with its
  limits, defaults, and failure behaviour spelled out there.
- Review flags a PR that adds README prose beyond these rules, and a PR whose
  behaviour change leaves the owning docstring out of date.

## Examples

`examples/` holds three workspaces, and each shows one shape on purpose.
`starter` is the smallest complete model: one class that writes `generate()`
alone, with the runtime's default `process_input()` and `process_output()`.
It stays that way; a change that adds either hook, or splits it into two
files, removes the example's reason to exist. `echo` and `waypoint` carry the
application/model split, and they are where that pattern is taught. Its rules
live in `skills/application-model-isolation`, which says the split is
optional and when to make it. All three leave `run()` to the runtime, so each
serves a stepped session with the same code; `echo` is the reference for one,
and its tests drive it as a client does.

The set is fixed. A new feature is shown in the existing example it fits,
never in a new one, and every version bump moves all three pins with it:
`skills/maintaining-examples` has the rules, and a unit test fails when a pin
falls behind.

## Skills

`skills/` teaches agents to write models on this runtime:
`application-model-isolation` (the application/model split), `avatar-app`
(talking-avatar models on `ReactorAvatarApp`),
`maintaining-examples` (the examples and their pins), `port-model`
(porting a research model and getting it serving on the platform, which is
where the code runs and is tested: how the port is written, with the command
standard in its `patterns/`, then remote build, deploy, and every error read
from the platform), `port-model-with-gpu` (the advanced path, only for a
person with a GPU node of their own: the source's example recorded as a
baseline and the port proven against it, step by step),
`instrumenting-observability`, and the migration skills for models written
for older runtimes.
They state facts about the runtime, so they follow it the way the README does:

- A PR that makes a statement in a skill wrong (a public symbol renamed, a
  default or a limit changed, a hook added or removed) updates that skill in
  the same PR. Internal refactors leave skills alone.
- Skills cite public names and their docstrings, never line numbers or private
  names, so an internal change cannot make them wrong.
  `tests/unit/test_skill_citations.py` imports every name a skill writes in
  full (`reactor_runtime.get_weights_path`) and fails on a rename until the
  skill follows. A bare name (`CommandError`) is not checked, so write a symbol
  in full where a rename would make the skill wrong.
- The PR that bumps the package version re-reads the runtime facts in
  `skills/port-model/references/port-on-reactor-app.md` §10, next to the
  example pins (`skills/maintaining-examples`).

## Reactor MCP and Reactor Docs MCP

Skills point model authors' agents at two public MCP servers. Name them this
way, Reactor MCP first, and link the docs rather than restate them:

- **Reactor MCP**, at `https://mcp.reactor.inc/mcp`, connects an agent to
  the author's Reactor account: projects, environments, revisions,
  instances, models, sessions, logs, usage, GPU capacity and pricing. After
  a deploy, it reads the same state as `reactor status`,
  `reactor environment instances` and `reactor logs`. A write, such as
  scaling, takes a second call with `confirm: true`; a connection gets at
  most 6 writes in 5 minutes and can be read only. In Claude Code, run
  `claude mcp add --transport http reactor https://mcp.reactor.inc/mcp`,
  then `claude mcp login reactor`; other clients are on
  https://docs.reactor.inc/resources/mcp-server.
- **Reactor Docs MCP**, at `https://docs.reactor.inc/mcp` (installed as
  `reactor-docs`), searches the docs and has no account access. The runtime
  pages are under `https://docs.reactor.inc/deploy`, indexed in
  https://docs.reactor.inc/llms.txt; append `.md` to a page for Markdown.

## Toolchain

`mise` is the task runner and pins the toolchain (uv, ruff, ty, lefthook, buf,
and nox) from `mise.lock`. Every command below is a mise task; a thin `make`
shim forwards the same names, so `make lint` runs `mise run lint`. `mise run
install` sets up a clone: deps, wire bindings, and git hooks.

```sh
mise run install      # deps + wire bindings + git hooks (first-time setup)
mise run lint         # ruff check, ruff format --check, and mise.lock drift
mise run format       # apply ruff formatting
mise run typecheck    # ty (strict)
mise run test         # unit + contract tests on the floor Python
mise run test-matrix  # unit + contract tests on every supported Python
mise run test-integration         # integration tests on the floor Python
mise run test-integration-matrix  # integration tests on every supported Python
```

- Python is owned by uv, not mise: `requires-python` in `pyproject.toml`
  (`>=3.12`) is the sole floor. Write modern syntax: `X | None`, builtin
  generics, `type` statements where they help. Never `Optional[...]`/`Dict[...]`.
- nox owns the supported-Python matrix (`noxfile.py`): each version is its own
  session, `mise run test-matrix` runs them all, and CI declares the same list
  in its workflow matrix.
- ty type-checks strictly. Do not weaken it with blanket ignores; a targeted
  `# type: ignore[ty:code]` needs a reason the reader can verify.
- Releases are version-driven. Merging a `uv version X.Y.Z` bump to main tags
  `vX.Y.Z`, publishes the GitHub release, and uploads to PyPI. Every other merge
  publishes an `X.Y.Z.dev<run>` pre-release on GitHub alone. CI writes the tag,
  so never tag by hand, and never edit the version field in an unrelated change.
  The bump moves every example's runtime pin with it, and its PR names the
  Reactor CLI change the release needs: the `reactor init` pin, or the
  `reactor.yaml` forms the CLI reads and writes (`skills/maintaining-examples`).

## Tests

Every PR that adds or changes behaviour ships tests in the same PR. Unit tests
live in `tests/unit/`, integration tests in `tests/integration/`, mirroring
the `src/reactor_runtime/` module layout. A failing test must surface its full
traceback — never wrap test execution in machinery that swallows exceptions
from worker threads or event loops.

The endurance suite (`endurance-tests/`) runs the runtime for a long stretch
and checks it releases what each connection held. It runs after every release
and on demand; PR CI runs a two-cycle smoke of it. A PR that adds state held
per connection or per session, adds a client-facing path, or changes what the
suite's launcher hooks must extend the suite in the same PR: see "When a change
needs this suite" in `endurance-tests/README.md`. Run it with
`mise run test-endurance`.

## Lints

`mise run lint` (ruff check, ruff format --check, and the mise.lock drift check)
and `mise run typecheck` (ty) must pass before a PR is opened. Do not disable
rules file-wide to silence a finding; fix the code or narrowly suppress with a
justification.

## Docstrings

Google style, enforced by ruff's pydocstyle rules. Docstrings document the
contract — what the caller can rely on — not the implementation.

- Every public module, class, and function has a docstring. Private helpers
  need one only when the name cannot carry the intent.
- One-line summary in the imperative ("Return the...", not "Returns the...").
  Add `Args:` / `Returns:` / `Raises:` sections when they say something the
  signature does not.
- This is the public surface model authors read. Write for them, not for
  maintainers of this repo.
- Docstrings of the public surface, with the HTTP models in `api/openapi.json`,
  are the reference documentation. State a limit, a default, or a failure mode
  where the symbol is defined, not only in prose elsewhere.

## Comments

Comments explain non-obvious intent, trade-offs, or constraints — things the
code cannot say. Before writing one, ask: does a reader who was not part of
this change's iteration need this? If not, delete it.

- Write the end state, as if the code has always been this way. No iteration
  narration: no "previously...", "no longer...", "switched from X to Y",
  "this used to be...". The reader has no context of how the code got here
  and does not care.
- No negations of former behaviour. Describe what the code does, not what it
  stopped doing.
- Never narrate what the code visibly does ("# loop over frames").
- No double negations ("not unsupported", "doesn't fail to...") — state the
  positive fact.

## PR descriptions

Two sections, both prose. The diff already lists what moved; the description
gives a reviewer the context the diff cannot.

```
## Why
One or two paragraphs: the problem, and why this is the right shape of fix.
Reference the user-visible behaviour, constraint, or design decision that
motivates the change.

## What Changed
Narrative that walks a reviewer through the change. Surface non-obvious
decisions, trade-offs, and anything that looks surprising in the diff.
```

Never enumerate files or paste a changelog ("Added X. Updated Y."). If the
public API changes, show idiomatic usage of the new surface — how it feels to
call, not just the signature.

## Commits

Every commit is signed off (`git commit -s`) — DCO is enforced in CI. Title
is an imperative sentence; body explains the why in 1–3 short paragraphs,
following the same end-state writing rules as comments.
