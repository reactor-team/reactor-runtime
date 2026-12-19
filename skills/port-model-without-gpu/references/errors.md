# Errors: how to read a failure, and how to fix it

`<env>` is the environment (`production`, `staging`); the project comes from the nearest `reactor.yaml`, or
`-p <org>/<name>`.

## Where each kind of message appears

| Source | Command | What it holds |
|---|---|---|
| Build output | printed by `reactor deploy <env>` | the image build: dependency resolution, `build.run` steps. It arrives in one block when the build ends |
| Deploy result | the same command, after the build | the plan against the account's allocation and regions; the rollout |
| Environment status | `reactor status <env>` | the revision's state (`deploying`, `ready`, `degraded`, `failed`, `stopped`) and instances by phase per region. `--wait-for ready --timeout <t>` exits non-zero if the revision fails |
| Instance table | `reactor environment instances <env>` | each instance from the platform's side: PHASE, time in it, RESTARTS, REASON, a one-line MESSAGE |
| Serve log | `reactor logs <env> --since 30m --raw` (`--follow` to tail) | what the model process printed: the runtime's JSON records, the full traceback in `exc_info`, the runtime's `step completed` records, the port's warm-up timing lines, memory lines and stuck-chunk stacks (`port-additions.md` §5) |
| Session log | `reactor logs --session <session-id>` | one session's records |
| Revisions | `reactor environment history <env>`, `reactor environment show <env> [-o json]` | what each revision deployed: image and weights digests, GPU, variables |
| Client messages | the client's `message` / `error` events | command refusals, the model's own messages |

Pull the errors and their tracebacks from the serve log (check one raw line for the field names first):

```sh
reactor logs <env> --since 30m --raw \
  | jq -Rr 'fromjson? | select(.level == "error")
            | "\(.ts) \(.attributes.instance_id) \(.msg)\n\(.exc_info // "")"'
```

Add `--instance <id>` (from `reactor environment instances`) to read one instance.

An agent connected to [Reactor MCP](https://docs.reactor.inc/resources/mcp-server) reads the same environment
status, instances and logs from the account; the CLI and Reactor MCP read the same state. A write through it, such as
scaling to 0, takes a second call with `confirm: true`.

## The rules

1. **Locate with the instance table, explain with the serve log.** The PHASE says where the instance stopped (the
   phases and what to check in each: [instance status](https://docs.reactor.inc/deploy/platform/status)) and the
   REASON why the platform thinks so (for example `waiting_for_capacity`, `image_pull_failed`, `load_failed`,
   `crash_loop`, `out_of_memory`); the serve log says what the model did. A load
   failure's traceback is the `exc_info` of the `model failed to load` record; read that record first, before the
   shutdown lines that follow it.
2. **Read the port's own lines for what happens inside a chunk.** How long each session step took is in the runtime's per-step timing ([`port-additions.md`](port-additions.md) §5), and each warm-up
   chunk's in the port's timing line;
   where a chunk or warm-up that keeps running is stuck is in the stuck-chunk timer's stack; memory growth and host
   memory against the container limit are in the memory line. A `crash_loop` whose log ends at a load step, with the
   memory line near the limit, is host memory: lower the load's peak (below).
3. **Warm-up turns session bugs into deploy failures.** A per-chunk bug or a GPU memory shortfall at the largest
   input fails `load()` as `load_failed`, with the traceback, before any user connects. A bug the warm-up does not
   reach shows in a session; its traceback is in the serve log.
4. **Free the GPU while you fix.** Stop the environment or go back to the last good revision:

   ```sh
   reactor scale <env> --desired 0
   reactor environment history <env>                 # find the last good revision
   reactor rollback <env> --to <revision> --dry-run  # then without --dry-run
   ```

   Rollback restores the image and weights and keeps the GPU, count, regions, variables and secrets.
   `reactor restart <env>` replaces every instance with the same settings.
5. **Give `loading` and `pending` a time limit of your own.** Set it from the expected warm-up time. A watcher
   stops on `load_failed`, `crash_loop` and phase `failed` as well as on `ready`.
6. **One deploy per fix, with everything fixed.** Each deploy builds the image, so read the whole traceback and fix
   everything it implies first; Phase 3's checks catch what reading the code can find. A setting change needs no
   build (the end of this file).

A watcher that follows rule 5 (adjust the patterns to what the table prints):

```sh
ENV=production
while sleep 30; do
  out="$(reactor environment instances "$ENV")"; date -u +%T; printf '%s\n' "$out"
  grep -Eq 'load_failed|crash_loop|[[:space:]]failed[[:space:]]' <<<"$out" && { echo PROBLEM; break; }
  reactor status "$ENV" | grep -Eq '(^|[[:space:]])ready([[:space:]]|$)' && { echo READY; break; }
done
```

## Common failures and their fixes

| You see | Cause | What to do |
|---|---|---|
| `crash_loop`, the log ends at a load step, the memory line near the host limit | the load's peak host memory is over the container limit | load shards one at a time straight to the GPU, `safetensors` with `device="cuda"`, `mmap=True` for `torch.load` |
| `load_failed` with `CUDA out of memory` | the model and its caches do not fit the GPU at the largest input | more GPUs per instance (a new GPU count, SKILL.md Phase 0), lower precision, or a smaller cache |
| `loading` well past the expected warm-up | warm-up is stuck | read the stuck-chunk stack in the serve log; scale to 0 meanwhile |
| `pending`, `waiting_for_capacity`, "No node has N free <GPU> in <region>" | no machine has N free GPUs of that type in the region | fewer GPUs per instance, or another type (`reactor environment update <env> --gpu …`) |
| `[Errno 28] No space left on device` | `/dev/shm` is full | keep large tensors out of shared memory and remove what you write there; the memory line shows `/dev/shm` use |
| The memory line at each session's first chunk rises with every session and never falls | state kept past the session's end: caches, captured graphs or per-session tensors still referenced | release it in `@session_ended`; confirm with several back-to-back sessions on one instance, comparing each session's first memory line |
| Multi-GPU: `WorkerTimeout: generate: no answer from every rank within …` | a rank skipped or reordered a collective, or a rank failed inside the chunk | set `TORCH_DISTRIBUTED_DEBUG=DETAIL` (`--var`): a mismatched collective then fails with each rank's shape. Set `call_timeout` above the slowest normal step |
| Multi-GPU: load waits with no error | one rank failed before a collective and the others wait in it | make every rank fail together at load ([`port-on-reactor-app.md`](../../port-model-e2e/references/port-on-reactor-app.md) §4); ranks other than 0 log at WARNING and above |

## Changing an environment without a build

Each command writes a new revision and, unless `--no-wait`, waits for the rollout. A setting it does not name keeps
its value. Every command takes `--dry-run`.

```sh
reactor environment update <env> --var KEY=VALUE           # a variable; replaces the running instances
reactor environment update <env> --unset KEY
reactor environment update <env> --gpu NVIDIA_B200x2       # GPU type and count per instance
reactor environment update <env> --weights <tag|digest|dir|hf://…@sha>
reactor environment update <env> --image <tag|digest>      # an image already pushed (reactor image list)
reactor scale <env> --desired 0                            # instance count; 0 stops every instance
```

Use it to flip a switch the code reads from the environment (a debug flag, a stuck-chunk bound, `call_timeout`), or
to scale. To change the GPU count, update the `world_size` in the model's config and pass a matching `--gpu TYPExN`.
