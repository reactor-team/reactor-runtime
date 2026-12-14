"""The files a robot policy keeps with each step result.

When the runtime saves step results (the manifest's ``step_results:``
block), each step is a numbered folder holding the runtime's own
``result.json``, which lists the folder's files, and every step that runs on
a capture keeps the files below: a step of the streamed policy loop and a
step of a stepped session alike. The runtime keeps each folder on the
model's disk for 300 seconds after it is written, then deletes it, so a
reader copies what it wants to keep within that time. Without the block, no
folder is saved, none of the files is built, and no frame is encoded.

Every episode ends in a folder of its own steps: the step that ends it keeps
its final ``episode.json``, and an episode that ends between two steps, or at
a step that keeps no file, gets one more folder, its end (see below). Read in
step order, a session's folders hold each of its episodes whole.

``step.json``
    What the step did: its numbers, the capture it observed, the chunk it
    computed, whether that chunk reached the clients, and what the robot
    reported it played of the chunk before::

        {"step": 7, "capture_time_us": 1712345678901, "episode_id": 2,
         "episode_step": 3, "sent": true, "chunk": [[0.1, 0.2]], "dt_ms": 20.0,
         "names": ["j0", "j1"], "extra": {}, "generate_ms": 41.3,
         "observation_age_ms": 44.0, "capture_to_action_ms": 47.9,
         "task": null, "skew_us": {"scene": 0}, "repeated": [], "missing": [],
         "executed_step": 6, "executed_rows": 4, "episode_end": false}

    ``executed_rows`` is the observation's
    :attr:`~reactor_runtime.apps.robot.Observation.executed_rows`: how many
    rows the robot reported, with ``executed``, it played of the chunk of
    step ``executed_step``, the newest chunk sent before the step's
    observation was taken. Both are ``null`` when the robot reported nothing
    for that chunk before then, when no chunk was sent yet, and when the
    report's wait timed out (``executed_timeout_ms``). A chunk the robot
    reports after the next observation is taken is in no ``step.json``.

``episode.json``
    The episode the step ran in, as it stood once the step was over::

        {"episode_id": 2, "task": "pick the cube", "seed": 7, "metadata": {},
         "steps": 4, "duration_ms": 150.2, "result": null, "reason": null,
         "detail": null}

    ``task``, ``seed`` and ``metadata`` are what ``start_episode`` gave;
    ``null``, ``null`` and ``{}`` when it gave none.

    ``result``, ``reason`` and ``detail`` are ``null`` while the episode
    runs. The step that ends it, by ``max_episode_steps`` or from
    ``process_output()``, carries how it turned out (``success``,
    ``failure`` or ``aborted``), what ended it unless it succeeded, the
    detail ``end_episode`` gave, and its final steps and duration.

An episode's end
    An episode that ends between two steps (``end_episode``, ``reset``, the
    robot leaving, the session ending), or at a step that keeps no file, as
    one whose ``generate()`` raised, gets one more step folder once the
    ``episode_ended`` message went out, which its ``result.json`` lists
    among its messages. It ran no policy step: its ``step.json`` marks it as
    the episode's end, every field but ``episode_id`` ``null``::

        {"step": null, "capture_time_us": null, "episode_id": 2,
         "episode_step": null, "sent": false, "chunk": null, ...,
         "executed_rows": null, "episode_end": true}

    beside the episode's final ``episode.json`` and, with ``save_captures``,
    its captures. The folder takes the session's next step number as any
    step does, so it counts as one of the session's steps; in a stepped
    session the next request takes the number after it.

With the class's ``save_observations`` on, the step also keeps what the
policy observed:

``inputs.mp4``
    One video stream per camera of the observation, in the order the class
    declares them; a camera missing from the observation has none. Each
    stream holds the capture's frame or, with a ``history`` above 1, the
    frames of the window, oldest first, at the class's ``fps``, encoded
    with the manifest's ``step_results:`` codec settings.

``state.json``
    The observation's ``state``, as ``generate()`` read it.

With the class's ``save_captures`` on, the episode's last folder, the step
that ends it or its end, also keeps every capture the robot sent during the
episode, as ``captures.jsonl`` and ``captures.mp4``;
:mod:`~reactor_runtime.apps.robot.captures` describes them.

A step reported with an error, as when ``generate()`` raised, keeps no file.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import av
import numpy as np

from reactor_runtime.apps.robot.captures import CAPTURE_FILES
from reactor_runtime.apps.robot.types import Actions, Observation
from reactor_runtime.core import MediaBundle, StepResultsConfig, TrackData, TrackInfo, TrackKind
from reactor_runtime.log import get_logger
from reactor_runtime.step_results.mp4 import write_mp4

logger = get_logger(__name__)

STEP_FILE = "step.json"
"""The file that says what one step did."""

EPISODE_FILE = "episode.json"
"""The file that says how the step's episode stood once the step was over."""

INPUTS_FILE = "inputs.mp4"
"""The file of the camera frames the step observed, with ``save_observations`` on."""

STATE_FILE = "state.json"
"""The file of the robot state the step observed, with ``save_observations`` on."""

ROBOT_FILES = frozenset({STEP_FILE, EPISODE_FILE, INPUTS_FILE, STATE_FILE, *CAPTURE_FILES})
"""Every file name a robot policy's step results hold besides the runtime's own."""


def step_record(
    *,
    step: int,
    capture_time_us: int,
    episode_id: int,
    episode_step: int,
    actions: Actions | None,
    sent: bool,
    generate_ms: float,
    observation_age_ms: float,
    capture_to_action_ms: float | None,
    observation: Observation | None,
    executed: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Return the contents of a step's ``step.json``.

    The actions' fields are ``null`` when ``generate()`` returned something
    other than :class:`Actions`; the observation's, when the step's input
    was not an :class:`Observation`. *executed* is the robot's report the
    step's observation took, as the step of the chunk and the rows played;
    ``executed_step`` and ``executed_rows`` are ``null`` without one.
    """
    return {
        "step": step,
        "capture_time_us": capture_time_us,
        "episode_id": episode_id,
        "episode_step": episode_step,
        "sent": sent,
        "chunk": None if actions is None else actions.chunk.tolist(),
        "dt_ms": None if actions is None else actions.dt_ms,
        "names": None if actions is None or actions.names is None else list(actions.names),
        "extra": None if actions is None else dict(actions.extra),
        "generate_ms": generate_ms,
        "observation_age_ms": observation_age_ms,
        "capture_to_action_ms": capture_to_action_ms,
        "task": None if observation is None else observation.task,
        "skew_us": None if observation is None else dict(observation.skew_us),
        "repeated": None if observation is None else sorted(observation.repeated),
        "missing": None if observation is None else sorted(observation.missing),
        "executed_step": None if executed is None else executed[0],
        "executed_rows": None if executed is None else executed[1],
        "episode_end": False,
    }


def episode_end_record(*, episode_id: int) -> dict[str, Any]:
    """Return the ``step.json`` of the folder that holds an episode's end.

    It has every key a step's ``step.json`` has: ``episode_id``, ``sent``
    false, ``episode_end`` true, and ``null`` for the rest.
    """
    record = dict.fromkeys(_STEP_KEYS)
    record.update(episode_id=episode_id, sent=False, episode_end=True)
    return record


def episode_record(
    *,
    episode_id: int,
    task: str | None = None,
    seed: int | None = None,
    metadata: Mapping[str, Any] | None = None,
    steps: int,
    duration_ms: float,
    result: str | None,
    reason: str | None = None,
    detail: str | None = None,
) -> dict[str, Any]:
    """Return the contents of a step's ``episode.json``."""
    return {
        "episode_id": episode_id,
        "task": task,
        "seed": seed,
        "metadata": dict(metadata or {}),
        "steps": steps,
        "duration_ms": duration_ms,
        "result": result,
        "reason": reason,
        "detail": detail,
    }


def encode_json(record: Mapping[str, Any]) -> bytes:
    """Return *record* as compact UTF-8 JSON.

    Raises:
        TypeError: A value JSON cannot represent.
        ValueError: A value refers to itself, or is not a finite number.
    """
    return json.dumps(record, separators=(",", ":"), allow_nan=False).encode("utf-8")


def encode_inputs(
    frames: Mapping[str, np.ndarray], fps: float, config: StepResultsConfig
) -> bytes | None:
    """Return the camera *frames* of one observation as an MP4 file, or ``None`` if it cannot.

    Each camera becomes one video stream, in the order of *frames*, playing
    its frame, or its window of frames, at *fps*, encoded with the codec,
    preset and quality of *config*, the manifest's ``step_results:``
    settings. Runs the encoder in the calling thread.

    Returns:
        The file's bytes. ``None`` when *frames* is empty, or a frame is not
        an ``(H, W, 3)`` ``uint8`` array or a batch of them, or the encoder
        fails; the reason is logged.
    """
    if not frames:
        return None
    bundle = MediaBundle(
        tracks={
            name: TrackData(TrackInfo(name, TrackKind.VIDEO), np.asarray(data))
            for name, data in frames.items()
        }
    )
    with tempfile.TemporaryDirectory(prefix="reactor-robot-inputs-") as directory:
        path = Path(directory) / INPUTS_FILE
        try:
            write_mp4(path, bundle, fps, config)
            return path.read_bytes()
        except (OSError, ValueError, TypeError, av.FFmpegError) as error:
            logger.warning("observed frames not saved", error=str(error))
            return None


_STEP_KEYS = tuple(
    step_record(
        step=0,
        capture_time_us=0,
        episode_id=0,
        episode_step=0,
        actions=None,
        sent=False,
        generate_ms=0.0,
        observation_age_ms=0.0,
        capture_to_action_ms=None,
        observation=None,
    )
)
"""The keys of every ``step.json``, in order."""
