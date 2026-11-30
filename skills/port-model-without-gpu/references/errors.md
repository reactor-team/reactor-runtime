# Errors: how to read a failure, and how to fix it

`<env>` is the environment (`production`, `staging`); the project comes from the nearest `reactor.yaml`, or
`-p <org>/<name>`.

## Where each kind of message appears

| Source | Command | What it holds |
|---|---|---|
| Build output | printed by `reactor deploy <env>`  | the image build: dependency resolution, `build.run` steps. It arrives in one block at the end, so silence during the build is normal |
| Deploy result | the same command, after the build | the plan against the account's allocation and regions; the rollout |
| Environment status | `reactor status <env>` | the revision's state (`deploying`, `ready`, `degraded`, `failed`, `stopped`) and instances by phase per region. `--wait-for ready --timeout <t>` exits non-zero if the revision fails |
| Instance table | `reactor environment instances <env>` | the platform's view of each instance: PHASE, time in it, RESTARTS, REASON, a one-line MESSAGE |
| Serve log | `reactor logs <env> --since 30m --raw` (`--follow` to tail) | what the model process printed: the runtime's JSON records, the full traceback in `exc_info`, the port's timing lines, memory lines and stuck-chunk stacks (`port-additions.md` §5) |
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

## The rules

1. **Locate with the instance table, explain with the serve log.** The PHASE says where the instance stopped
   (`pulling_image`, `syncing_weights`, `loading`, `failed`, `crash_loop`); the serve log says why. A load
   failure's traceback is the `exc_info` of the `model failed to load` record. The uvicorn
   `CancelledError … graceful shutdown exceeded` traceback after it is the shutdown, not the cause.
2. **What the platform cannot see, the port logs.** A chunk that never finishes and never raises leaves the
   instance `in_session` or `loading` and the client may keep receiving frames; only the stuck-chunk timer's stack
   names the line. A process killed for host memory leaves no traceback; only the memory line's RSS against the
   limit shows it. A per-chunk slowdown shows only in the timing line. Fix the port's logging first if a failure
   left none of these.
3. **When the platform and the log disagree, the log is right.** `crash_loop` with "The model crashed. Its logs
   have the cause." and a log that just stops at a load step is host memory until shown otherwise. `reactor status`
   `ready` with sessions refused is a platform-side problem: report it with the session ids.
4. **Warm-up turns session bugs into deploy failures.** A per-chunk bug or a GPU memory shortfall at the largest
   input fails `load()` as `load_failed`, with the traceback, before any user connects. A bug the warm-up does not
   reach shows only in a session: the client may see only DISCONNECTED, and the cause is in the serve log.
5. **A failing instance keeps its GPU.** It restarts in a loop and holds the GPU the whole time. While a fix is
   built, stop it or go back to the last good revision:

   ```sh
   reactor scale <env> --desired 0
   reactor environment history <env>                 # find the last good revision
   reactor rollback <env> --to <revision> --dry-run  # then without --dry-run
   ```

   Rollback restores only the image and weights; it keeps the GPU, count, regions, variables and secrets.
   `reactor restart <env>` replaces every instance; one instance cannot be restarted on its own.
6. **Two states never end on their own; give them a limit of your own.** `loading` past the expected warm-up
   (there is no startup timeout) and `pending` with `waiting_for_capacity`. A watcher stops on `load_failed`,
   `crash_loop` and phase `failed` as well as on `ready`, or it waits forever on a load failure.
7. **One deploy per fix, with everything fixed.** Remote builds share no layer cache, so each deploy rebuilds
   every dependency. Read the whole traceback and fix everything it implies first; Phase 3's checks catch what
   reading the code can find. A setting change needs no build (the end of this file).

A watcher that follows rule 6 (adjust the patterns to what the table prints):

```sh
ENV=production
while sleep 30; do
  out="$(reactor environment instances "$ENV")"; date -u +%T; printf '%s\n' "$out"
  grep -Eq 'load_failed|crash_loop|[[:space:]]failed[[:space:]]' <<<"$out" && { echo PROBLEM; break; }
  reactor status "$ENV" | grep -Eq '(^|[[:space:]])ready([[:space:]]|$)' && { echo READY; break; }
done
```

## Messages that do not say what happened

These are the failures where the message alone leads to the wrong fix. Search this table for the text you see.

| You see | What happened | What to do |
|---|---|---|
| PHASE `failed`, REASON `image_pull_failed` right after a new image; `reactor deploy` may exit with "revision N failed" | the new image was not yet pullable; it clears on its own within minutes | wait and re-read the instance table; change nothing. Count it as a failure only if it persists |
| PHASE `crash_loop`, "The model crashed. Its logs have the cause.", the log stops at a load step with no traceback | the kernel killed the process for host memory (rule 3) | lower the load's peak host memory: load shards one at a time straight to the GPU, `safetensors` with `device="cuda"`, `mmap=True` for `torch.load` |
| PHASE `loading` for far longer than warm-up, no REASON | warm-up is stuck (rule 2) | read the stuck-chunk stack in the serve log; scale to 0 meanwhile |
| PHASE `pending`, `waiting_for_capacity`, "No node has N free <GPU> in <region>" | the account's N GPUs are on different machines; it never resolves | fewer GPUs per instance, or another type (`reactor environment update <env> --gpu …`) |
| `[Errno 28] No space left on device` | `/dev/shm` is full, not the disk | keep large tensors out of shared memory and remove what you write there; the memory line shows `/dev/shm` rising before it |
| Multi-GPU: `WorkerTimeout: generate: no answer from every rank within …` | a rank skipped or reordered a collective, or a rank failed inside the chunk | set `TORCH_DISTRIBUTED_DEBUG=DETAIL` (`--var`): a mismatched collective then fails with each rank's shape. Set `call_timeout` above the slowest normal step |
| Multi-GPU: load hangs, no error | one rank failed before a collective and the others wait in it | make every rank fail together at load (`port-additions.md` §4); ranks other than 0 log only WARNING and above |
| 0 instances later, no revision or reason recorded | unknown | `reactor scale <env> --desired 1`; check `reactor status <env>` before handing a link out |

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

Use it to flip a switch the code reads from the environment (a debug flag, a stuck-chunk bound, `call_timeout`),
change the GPU count of a port that derives `world_size` from the visible GPUs, or scale.
