# Endurance tests

Long runs that check the runtime lets go of everything a client held once the
client is gone. A unit test cannot see a leak like this: it takes a real
runtime serving real clients, cycle after cycle.

## How a run works

- The runtime runs from source in its own process, started by
  `endurance/launcher.py`. The launcher boots it the way `reactor-runtime` does and adds
  one test-only route, `GET /_endurance/probe`. The published package is not
  changed.
- The model is `model/tracked_echo.py`: `examples/echo` with a fixed burst
  (`ENDURANCE_BURST`, default 30 frames), so every emit is a clip-sized batch.
  It keeps a weak reference to each batch it emits, so the probe can tell
  whether anything still holds one.
- The client is a bare `reactor_webrtc` peer (`endurance/harness.py`). It does the
  runtime's HTTP signaling and control messages itself, over localhost, with
  no client SDK in between: `V1Client` speaks the v1 protobuf protocol, as
  current SDKs do. `abrupt_disconnect` runs it in a process of its own, to kill it.
- After every cycle the test waits for the runtime to drop the connection and
  finish tearing it down, then reads the probe and samples the runtime's
  process. Each reading is one sample.

## What is checked

Exact counts, which must be 0 on every cycle:

| Count | What it means |
|---|---|
| `short_cycles` | A cycle whose client got fewer than its 60 frames back: it did not exercise what the scenario claims to. |
| `unreleased_connections` | A connection still in the runtime's registry 30 s after its client left. The detail reports how long the runtime took to drop the others, which is how fast it notices a client is gone. |
| `unanswered_requests` | v1 only: a cycle where the publish, the schema request or a command was refused or never answered, or a notice the client was owed (a stop's `session_ended` or `moderation`) never arrived. |
| `failed_stops` | `session_churn` only: a cycle whose stop was refused, did not drop the client, came to a session that was not orphaned when it should have been, or left the session not ready again. Each names the stop it happened on. |
| `pacers_holding_output` | A media pacer that still reaches model output after it stopped. Checked the moment it stops, so it does not depend on when garbage collection runs. |
| `pinned_batches` | Model output the cyclic garbage collector freed: nothing but reference-cycle garbage held it. |
| `live_connections`, `live_peers`, `live_pacers` | Transport objects still alive after a collection, with no client connected. |
| `live_client_stats` | Connections the runtime still keeps client-stats state for, with no client connected. |
| `live_participants` | Room participant connections still alive after a collection, with no participant in the room. |
| `live_rooms_leaving` | Room connections still joining or leaving their LiveKit room after a collection, with no session open: a leave the runtime stopped waiting for that never finished. |
| `live_step_requests` | Step requests whose order the runtime still keeps for a connection, or whose failure the model still keeps, with no client connected. |
| `live_step_decoders` | Video decoders a connection opened for its encoded step frames, one per input track for the stream it carries across steps, still alive after a collection, with no client connected. |
| `live_step_encoders` | Video encoders the runtime held for a connection's encoded step results, one per output video track for the stream it carries across steps, still alive after a collection, with no client connected. |
| `live_local_files` | Step file copies the runtime made and never released through `close()`, counted from the copies made and released since start. A copy that garbage collection removed because no path released it stays counted. Echo supplies a local sidecar file on each step; these scenarios keep step storage disabled. |
| `live_open_artifacts` | Folders of artifacts the model did not submit, copies into one, and downloads that still hold a submitted one, with no client connected. Echo makes one with a local file on each step and discards it; when a session ends it submits one and leaves one unfinished with a file still open, which the runtime closes and discards. |
| `live_recorder_threads` | The recorder's per-session threads (`recording-feed`, `recording-watch`) still alive while no session is being recorded: a recording that did not unwind with its session. A scenario that keeps one session open reads 0 here; `session_churn` stops a recorded session every cycle. |
| `live_input_streams` | Streams a v1 client pushed on the data channel that the runtime still holds open, with no client connected. A stream ends when its client disconnects, and the runtime forgets the open ones when the session ends. |
| `live_avatar_replies` | The replies, calls, interrupted replies and held reports a talking avatar (`ReactorAvatarApp`) holds for its session, with no session running; always 0 for any other model. |
| `live_observed_states` | Stamped robot states a robot model still keeps from `observe` messages, with no client connected. Read from any model that keeps them; every other model reads 0. |
| `live_observed_states` | Stamped robot inputs a robot model still keeps, with no client connected: the states of its `observe` messages, and the states and camera frames its synchronizer holds for a capture not yet joined. Read from any model that keeps them; every other model reads 0. |
| `live_observed_states` | Stamped robot inputs a robot model still keeps, with no client connected: the states of its `observe` messages, the states and camera frames its synchronizer holds for a capture not yet joined, and those its history window keeps for the observations to come. Read from any model that keeps them; every other model reads 0. |
| `live_connection_roles` | Connections a robot model still keeps a role for, taken with `join`, with no client connected. Read from any model that keeps them; every other model reads 0. |
| `live_executed_reports` | What a robot model still keeps of the robot's `executed` reports, with no client connected: the step of the newest chunk of actions it sent, the report its policy loop waits for under `trigger = "executed"`, and the rows reported for the next observation. Read from any model that keeps them; every other model reads 0. |
| `live_episodes` | Episodes a robot model still keeps running with no client connected: the robot left and its episode did not end. Read from any model that has episodes; every other model reads 0. |
| `tasks` | asyncio tasks on the runtime's loop; must never rise above the reading taken before the first client. |
| `child_processes` | Processes the runtime started, at any depth, an exited one nobody reaped included; must never rise above the reading taken before the first client. |
| `shm_blocks`, `shm_bytes` | The distributed package's shared-memory blocks in `/dev/shm` (`rr*`); must never rise above the first reading. Judged only for a runtime with worker processes, and Linux only: elsewhere they are not files, and the run says they were not measured. The count covers the whole machine, which a CI runner gives to one scenario; run locally, it assumes nothing else on the machine uses the distributed package meanwhile. |

Trends of the runtime process (RSS, CPU per cycle, threads, file
descriptors, and the RSS of its child processes, with its slope, when it has
any): the last third of the run against the middle third, after a
warm-up of `ENDURANCE_WARMUP_SECONDS` (default 120). RSS is also judged by
its slope over the last two thirds, in MB per hour (`rss_slope`), judged
only when those samples span 75 minutes or more, as a two-hour run's do; a
shorter run reports the rate as ⚪ Not judged. A slope over the limit still
passes when the climb is levelling off: the last third rose at most two
thirds of what the middle third rose, and a line fitted over the last third
alone climbs no faster than the limit. A run too short to judge a
trend ends in ERROR rather than in a verdict; a failed count still fails it.
The runtime runs with `MALLOC_ARENA_MAX=2` unless the environment sets it:
with glibc's default of up to 8 arenas per core, each keeping the most memory
it ever held, RSS climbs to a plateau set by the core count, not by a leak.
The probe also calls `malloc_trim(0)` after its collection, so each reading
counts live memory rather than the free memory glibc keeps cached.

## Scenarios

| Scenario | What it does |
|---|---|
| `connection_churn_v1` | One session. Each cycle a client that speaks v1 protobuf, as current SDKs do, joins, streams a webcam both ways until 60 frames come back, and leaves. It also requests the schema and, once a second, pings, sends client stats and a `set_effect` or `set_intensity` command, and pushes a short audio stream to the `mic` input, which it ends on the next tick, so it always leaves with one open. Every request must be answered without an error and no stream refused (`unanswered_requests`), and no stream may stay open once the client has left (`live_input_streams`). |
| `room_participant_churn` | One session connected to a LiveKit room, the room connection open throughout. Each cycle a participant joins the room, requests the schema and runs a command over the Reactor protocol, calls an RPC method that runs a command, sends a data packet on a topic that runs one, publishes a `webcam` track the session reads by name, sends a microphone byte stream on the topic mapped to `mic`, and leaves. Every request that has an answer must get it, and the topic command must get none; the runtime's own counts must also show that the model's handler ran the topic command, which the runtime did not reject, and that frames arrived on both inputs, since LiveKit accepts a packet, a track, or a stream whether or not the runtime uses it (`unanswered_requests`). Needs a LiveKit server (`LIVEKIT_URL`), and skips without one or against a runtime that serves no LiveKit transport. |
| `room_leave_unanswered` | Each cycle starts a session, connects it to a LiveKit room through a relay (`endurance/relay.py`), and stops it while the relay has stopped answering, holding the connection open and forwarding nothing, as a server that no longer responds does. The session must be ready again within 6 s while the room is silent (`failed_stops`). The relay answers again after 12 s, and the room's leave, which ran on past the runtime's bound, must finish: the loop must be back to the tasks it ran before any session (`tasks`). With `ENDURANCE_ICE_FORWARDER_PORT` set, every cycle's room connection goes through an ICE forwarder on that one UDP port, addressed on loopback, so a leave that still holds the port refuses the next cycle's room connection with a 409 (`failed_stops`). Needs a LiveKit server (`LIVEKIT_URL`), and skips without one or against a runtime that serves no LiveKit transport. |
| `session_churn` | Each cycle starts a session under a fresh id, a v1 client streams until its 60 frames come back, pushing a short audio stream to the `mic` input once a second and leaving one open, and the session is stopped: in turn a plain stop, the client leaving first and the orphaned session stopped after, a stop with a close reason, and a moderated stop. The last two owe the client its `session_ended` or `moderation` notice before the connection closes. Once the session is ready again, the artifact the model submitted as it ended is listed and its files downloaded (`failed_stops`), and the runtime is read. |
| `avatar_session_churn` | Each cycle starts a session of the fake talking avatar in `model-avatar/` under a fresh id. A v1 client that publishes nothing joins and receives the avatar's frames until 60 come back, pushing a short reply as a stream to `agent_audio` once a second; every third reply, from the second, is longer, and it cuts that one with `clear_buffer` 0.25 s after pushing it, well within the cycle, while its first frames play and the rest is queued or rendering, leaving that stream open. The session is then stopped, and once it is ready again the avatar must hold no reply, call or interrupted reply whose frames still play out (`live_avatar_replies`). Every `clear_buffer` must be answered (`unanswered_requests`). It runs three times, as the avatar's `on_interrupt()` flushes the whole output (the class's default), only `main_audio`, or nothing (`ENDURANCE_AVATAR_FLUSH`); the last two skip on a runtime whose `output.flush()` takes no `tracks`. |
| `multi_connection` | One session shared by several clients. Each cycle a v1 client publishes the webcam, and three v1 viewers that publish nothing, receive-only with no webcam track negotiated, join and each get 60 frames of the same output. They leave in two steps, in turn the viewers first or the publisher first; when the publisher leaves first, a new publisher takes over the webcam while the viewers stay, and must be granted it. |
| `steady_stream` | One v1 client stays connected for the whole run, streaming while it pings, sends client stats and a command once a second. The runtime is read every 15 s as it streams: what the live connection holds (`live_*`, `tasks`) must never rise above the first reading, `pacers_holding_output` and `pinned_batches` stay 0, and every interval gets 60 frames back. Once the client leaves, the reading after teardown must be 0 on every count (`*_after_close`), with the tasks back to the reading before it joined. The trends judge the streaming readings. |
| `distributed_echo` | The v1 connection churn on `model-distributed/`, where the echo's engine runs in a worker process behind a `DistributedRunner`, so every frame crosses to the worker and back through shared memory. |
| `split_echo` | The v1 connection churn on `model-split/`, the echo split in two: the runtime serves the application half, and the scenario starts a model server (`python -m reactor_runtime.model_server`) beside it, so every frame crosses its socket and shared memory. The session's one link to the model server lasts the run. It runs twice: the model returns each result from `step()`, then returns a future a completion thread resolves (skipped on a runtime that takes no futures); after every cycle the model-server probe must report zero retained requests. |
| `abrupt_disconnect` | The v1 churn, with each client in its own process (`endurance/abrupt.py`), killed with `SIGKILL` a moment after its frames came back instead of closing. The runtime learns the client is gone only from the wire going silent, as it does when a client crashes or loses its network. |
| `stepped_session_churn` | One long-lived stepped session. Each cycle a v1 client declares `x-reactor-encoded-step-frames` in its offer, requests 10 steps one after another, each setting the effect through `state` and carrying one webcam frame in `media_input`, raw and encoded in turn, and pushes one encoded webcam frame with `PushFrames` before each step but the first, its encoded frames, pushed and requested, one stream across its messages that the runtime decodes on one decoder per track, waits for every result, and closes. When the answer declares the attribute back, each result's output video comes encoded on the connection's encoder, one stream the client decodes from a keyframe. Every step must run (`short_cycles`), every request must get its result, carrying the effect the step applied as its data and output frames that decode, and the answer must declare the attribute back exactly when the runtime can carry encoded step frames, raw otherwise (`unanswered_requests`). |
| `robot_observe_churn` | The v1 connection churn on `model-robot/`, the tracked echo built on `ReactorRobotApp`. With every frame the client also sends an `observe` message carrying the frame's capture stamp and a robot state, more than the model's observe buffer holds, so it fills and evicts. The model echoes a frame only once its state has joined it by stamp, so every frame back went through the camera reader and the synchronizer. The model's observations hold a `history` of three instants, so it keeps a window of recent frames and states for the session. Every tenth frame the client sends a malformed `observe`, which the contract must refuse with `invalid_command` (`unanswered_requests`). Before its first frame the client joins as `robot`, which must be answered with `joined` in that role, and asks for a role the model does not have, which must be refused with `unknown_role` (`unanswered_requests`). It then reports its clock offset with `clock_offset`, which must be acknowledged, and a malformed one, which the contract must refuse with `invalid_command`, and asks for `get_robot_status`, which must be answered with `robot_status` (`unanswered_requests`). The model steps only inside an episode, so the client starts one with `start_episode`, which must be answered with the `episode_started` of the episode, and starts it again, which must be refused with `episode_running` (`unanswered_requests`); every connection must hear `episode_started` before the episode's first `actions`, and every `actions` message must name that `episode_id` and carry its `episode_step` (`unanswered_requests`); it leaves without ending it. The model runs with `trigger = "executed"` and returns a chunk of actions every step: the client answers each `actions` message with an `executed` report on its step, which must be acknowledged (`unanswered_requests`), and the next step waits for it, so every frame back also went through that wait. Once the client has left, the model must keep no stamped input (`live_observed_states`), no role (`live_connection_roles`), no chunk, wait or report (`live_executed_reports`) and no running episode (`live_episodes`). |

## Running it

```sh
ENDURANCE_DURATION_SECONDS=600 mise run test-endurance
# One scenario:
mise run test-endurance endurance-tests/tests/test_connection_churn.py
# A smoke run, as PR CI does: two cycles, or one per stop for session_churn,
# judged only on what each cycle shows on its own.
ENDURANCE_SMOKE_CYCLES=2 mise run test-endurance
# The room scenarios, against a local dev LiveKit server.
LIVEKIT_URL=ws://127.0.0.1:7880 mise run test-endurance endurance-tests/tests/test_room_participant_churn.py
LIVEKIT_URL=ws://127.0.0.1:7880 mise run test-endurance endurance-tests/tests/test_room_leave_unanswered.py
```

Each run writes `endurance-results/<scenario>.json`, `-report.md` and
`-summary.txt`, plus the runtime's log. In CI, the **Endurance Tests**
workflow runs every scenario on demand: `duration_minutes` sets the length,
and `runtime_ref` tests another tag or commit's runtime source with the
current suite. It swaps in only `src/reactor_runtime`: the dependencies
(`uv.lock`, so `reactor-webrtc` among them) and the wire bindings stay the
current ref's. A `v3.8.2` run, for example, uses this ref's `reactor-webrtc`,
not the one 3.8.2 shipped with. That measures a leak in the runtime's own
code; a leak in a dependency can pass or fail differently from the release
itself, so read such a result as the runtime's code, not as what shipped.

The checks and the reports (`endurance/trends.py`, `endurance/report.py`)
need no runtime, and their unit tests under `unit/` run with the rest of the
test suite. So does `unit/test_launcher_targets.py`, which checks that what the
launcher hooks still has the shape it expects.

## Adding a scenario

Add `tests/test_<name>.py`. A scenario is a loop of cycles: `run_cycles(...)`
(`endurance/churn.py`) runs its cycle until the deadline, reads the runtime
once the cycle's client is gone, and checks and reports the run. A churn of a
different client is one call to `run_churn(...)` with a `BareClient`
subclass, or with any client that has its `run()` and `unanswered`
(`ChurnClient`). A scenario that does more per cycle passes `run_cycles` its
own cycle, as `session_churn` does. CI runs each collected test as its own job
with the whole duration, so a parametrized scenario (`split_echo`) gets one job
per case.

## When a change needs this suite

The suite keeps its value only if new features join it. Check this list on
every PR that touches the runtime:

- **State held per connection or per session** (objects, tasks, threads,
  buffers, caches, file descriptors, processes, shared memory): say which
  existing count covers it (`live_connections`, `live_peers`, `live_pacers`,
  `tasks`, `child_processes`, `shm_blocks`, the trends), or
  extend the probe in `endurance/launcher.py` with a count that does. The
  `split_echo` scenario uses `endurance/model_server_launcher.py` to count the
  requests the model server holds and requires zero after every cycle.
- **A new client-facing path** (commands, uploads, client stats, clips and
  recordings, several clients on one session, a control protocol version):
  add a scenario that drives it, or extend an existing one. Today's scenarios
  cover the v1 control protocol, commands and client stats, streams
  pushed on the data channel, a talking avatar's replies and interrupts, a client
  that dies without closing, sessions started and stopped, with and without a
  close reason or a moderation verdict, several clients on one session, one
  connection streaming for hours, a model run in worker processes, stepped
  sessions with their step requests and pushed frames, room participants with their RPC and
  data-topic commands and media inputs, room connections closed while
  their server does not answer, and a robot client's stamped `observe` state, its `join`, its `executed` reports and its episode. Every streamed session is recorded, as in a
  deployed model, but uploads and clip requests have no scenario yet.
- **A change to what the launcher hooks** (`MediaPacer.stop`,
  `http_server.build_app`, `Runner._connections`, the transport classes the
  probe counts): update `endurance/launcher.py` in the same PR.
  `unit/test_launcher_targets.py` and the smoke job fail if you do not.
- **A new check**: show it fails on the commit before the fix it guards and
  passes after it, the way `pacers_holding_output` was validated against the
  pacer fix.
