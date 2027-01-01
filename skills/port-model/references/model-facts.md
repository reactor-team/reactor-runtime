# Model facts and examples for a port

## Find the release

From a paper or project page, follow the authors' links to the inference repository, checkpoint
and runnable example for the same model variant. Record the source commit, weight revisions,
access requirements and terms for the code, weights and example media. If a required file or
permission is missing, say which part of the request it blocks. Proceed only with supported,
authorized parts.

For each requested interaction, trace the example through the inference entry point. Record the
paper's claim (if any), what the release implements and what the port will expose. Cite the
relevant section and code or config. Label any feature rebuilt from the paper or supplied by a
service. For example, a text encoder alone is no evidence of a released prompt planner. Trace
which inputs use the planner and which bypass it. Get permission before sending prompts or
frames to an external provider.

## Report the facts at the start

Before any long run, send a table with each fact, its value with units and its source (file and
symbol or config key). Use the person's own template if supplied. Include any questions the
porting path calls for in the same message. On Serve, keep the facts, examples and test results
in the workspace README beside the [untested decisions](port-additions.md#3-write-down-the-decisions-that-never-ran).
On a GPU node, include them in the Phase 9 report.

- Read the code, config, README and checkpoint metadata. Mark missing values **unknown** and
  say where you looked. Record actual measurements alongside any discrepancies.
- Separate choices a session can make from values fixed by the checkpoint. State each limit
  the code enforces and what happens there (error, rolling window or loss of quality).

| Fact | What to state |
|---|---|
| What it is | one sentence: task (text-to-video, image-to-video, video-to-video, action-driven world model…), architecture family, parameter count |
| Inputs | each input with its **modality** (text, image, video, movement), its **role** (prompt, first frame, reference, action…), and whether the source takes it once or per chunk |
| Outputs | each output track: video (frame size, channels), audio (sample rate), anything else |
| Chunk size | video frames per chunk, and the latent frames behind them |
| Forwards per chunk | Count network calls in the chosen configuration. Classifier-free guidance can run both branches in one batched call or two separate calls per step. Count text and action encoder calls separately and say how often they run. |
| Resolution | the trained resolution or supported list, and the example's choice |
| Trained fps | the rate the model was trained at, and where it is read |
| Maximum length | frames or seconds per session, what enforces it, and what happens at the limit |
| Conditioning over time | whether prompt or actions can change at a chunk boundary, from how the code applies them |
| Weights | checkpoint size on disk, the files loaded, precision |
| GPU need | memory the source states or a README requirement, and the GPU it was run on; "unknown" when the source is silent |
| Licence | the code's and the weights' licence names |

## Hand the examples to the app builder

Keep one reproducible example per supported interaction. Start with the
authors' example and fill in the served behaviour as you test. Give the app builder the served
schema, the [input table](port-on-reactor-app.md#2-classify-every-argument-of-the-original) and
the local endpoint or deployed model name (`<org>/<name>` or `<org>/<name>:<environment>`).

| For each example | Record |
|---|---|
| Source | Link the original prompt, assets and settings. Keep any adaptation alongside the original and explain why it changed. Label a new test when there is no upstream example. |
| Inputs in order | List setup commands, reference order, start, any live change and when to send it. If the app rewrites a prompt, distinguish the user's text from the input the model received. |
| Expected effect | Say what should change on screen or in the audio, what should stay fixed and which limits apply. |
| Observed effect | Record the session result and evidence, including misses, drift or an untested change. |

For a model with camera controls, ask for a left pan during playback. A viewer should see the same landmarks
move right. If only the command reply was checked, mark the motion **untested**. On the GPU path,
keep extra tests separate from the exact inputs used for source replay.
