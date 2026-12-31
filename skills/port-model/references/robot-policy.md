# Port a robot policy

A robot policy takes camera frames and robot state and returns action chunks. It is not a video
stream, so the video parts of this skill do not apply to it. This file says which phases of
`SKILL.md` to keep, which to replace, and what replaces them.

This is a first version. It does not teach the port itself: the policy guide in the docs does, and
it is the one source for the steps, the commands and the contract.

- Guide, as Markdown for an agent: https://docs.reactor.inc/robotics/guides/agent/port-and-deploy.md
- The same guide for a person: https://docs.reactor.inc/robotics/guides/port-and-deploy
- Template with CPU tests and its own `PORTING.md`:
  https://github.com/reactor-team/reactor-cookbook/tree/main/models/cosmos3-policy-droid

Read the guide before you write code. When this file and the guide disagree, the guide is right.

## Which phases apply

| Phase of `SKILL.md` | For a policy |
|---|---|
| 0. Account, project, GPU allocation | As written |
| 1. Read the source and the weights | As written, and also write down the contract (below) |
| 2. Write the port | Replaced: start from the template, as the guide's Steps 1 and 2 say. Skip `streaming-refactor.md` and `patterns/` |
| 3. Checks before a deploy | As written. The GPU-free tests are the template's tests, adapted to your contract |
| 4. Weights | As written |
| 5. Deploy, 6. Read errors | As written, with one change to the exit (below) |
| 7. Session check | Replaced: the guide's client test. Skip `checklist.md`'s video checks |

`application-model-isolation` applies in full: the application half must import with no torch and no
weights, or the schema and the tests cannot run on the machine you work from.

## The contract comes first

A video port can be judged by eye. A policy cannot: a wrong joint order or a wrong unit returns a
chunk of the right shape that moves a robot wrongly. Before Phase 2, read these from the source and
write them in the port's notes, each with the file and line it came from:

- every camera view: its name, order, resolution and rate;
- the robot state: fields, order and units;
- the action: chunk length, width, order of the values, units, and absolute or relative targets;
- the gripper convention;
- the prediction protocol: what releases the next chunk (for the template, feedback on the last
  executed step), and what `reset` clears between episodes.

When the policy matches the template's contract, keep it. When it does not, change the type
declarations, the input parsers, the observation and action mappings, the tests and the client test
together, as the guide says. A value the source does not state goes on the list of decisions that
never ran ([`port-additions.md`](port-additions.md) §3); do not guess a unit.

## Which base class

Follow the guide and the template: a plain `ReactorApp`. The runtime also has
`reactor_runtime.apps.robot.ReactorRobotApp` ([`port-on-reactor-app.md`](port-on-reactor-app.md)
§10), which is experimental and has no template yet. Use it only when the person asks for it.

## Exit of the deploy, for a policy

The deploy is done when the environment is `ready` and the log shows `load()` and the warm-up, with
the time of one warm-up prediction. The timing line per warm-up chunk and the memory line that
`port-additions.md` §5 asks for still apply: log the time of each prediction and the model's memory.

## Session check, for a policy

Run the guide's client test against your model. It passes when:

- the first reply is an action chunk of the declared shape, with finite values in the declared range;
- a second chunk arrives only after the feedback the protocol asks for;
- `reset` starts a new episode at step zero.

A person who knows the robot must still judge the actions. Say so in the summary, and say which
contract values came from the source and which you chose. Then scale the environment to zero, as the
guide's last step says.
