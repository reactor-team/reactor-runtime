"""The base class of a robot policy, :class:`ReactorRobotApp`."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import math
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, ClassVar, get_type_hints

import numpy as np

from reactor_runtime.apps.robot.chunk import ActionChunk
from reactor_runtime.apps.robot.embodiment import Embodiment, check_embodiment
from reactor_runtime.apps.robot.episodes import (
    EPISODE_MODES,
    EPISODE_RUNNING,
    INVALID_EPISODE,
    NO_EPISODE,
    NOT_IN_EPISODE,
    RESULTS,
    Episode,
    EpisodeEndReason,
    EpisodeLifecycle,
    EpisodeMode,
    EpisodePhase,
    EpisodeResult,
    episode_hooks,
    episode_seed,
    parse_episode_start,
    thaw_json,
)
from reactor_runtime.apps.robot.executed import (
    INVALID_EXECUTED,
    TRIGGERS,
    ExecutedError,
    ExecutedReports,
    Trigger,
    check_executed_timeout,
    parse_executed,
)
from reactor_runtime.apps.robot.history import HISTORY_FILL, HistoryFill, HistoryWindow
from reactor_runtime.apps.robot.loop import (
    READ_POLL_S,
    PolicyPacer,
    ViewEmitter,
    read_camera,
)
from reactor_runtime.apps.robot.messages import (
    INVALID_ACTIONS,
    STEP_FAILED,
    ActionsFailed,
    ActionsMessage,
    EpisodeEnded,
    EpisodeStarted,
    FramesRefused,
    StepFailure,
    actions_data,
    actions_message,
)
from reactor_runtime.apps.robot.observe import (
    ObserveBuffer,
    StampedState,
)
from reactor_runtime.apps.robot.proprio import Proprio
from reactor_runtime.apps.robot.results import (
    EPISODE_FILE,
    INPUTS_FILE,
    ROBOT_FILES,
    STATE_FILE,
    STEP_FILE,
    encode_inputs,
    encode_json,
    episode_record,
    step_record,
)
from reactor_runtime.apps.robot.roles import (
    ALREADY_JOINED,
    COMMAND_NOT_ALLOWED,
    DEFAULT_ROLES,
    NOT_JOINED,
    OPERATOR,
    UNKNOWN_ROLE,
    Joined,
    Role,
    check_roles,
    not_allowed_reason,
    unknown_role_reason,
)
from reactor_runtime.apps.robot.roles import command_roles as _command_roles
from reactor_runtime.apps.robot.status import (
    GET_ROBOT_STATUS,
    INVALID_POLICY_ENABLED,
    STATUS_INTERVAL_S,
    LatencyWindow,
    RobotStatus,
    observe_counts,
    runtime_now_us,
    sync_counts,
)
from reactor_runtime.apps.robot.stepped import (
    STATE_TRACK,
    CaptureRefused,
    RequestedCapture,
    StepViews,
    requested_capture,
    send_to_others,
)
from reactor_runtime.apps.robot.sync import (
    ON_LATE,
    InputSynchronizer,
    OnLate,
    Pushed,
    SyncStats,
)
from reactor_runtime.apps.robot.types import (
    Actions,
    InvalidActionsError,
    Observation,
    _ActionsTypeError,
    _ActionsValueError,
)
from reactor_runtime.apps.robot.views import declare_views, resolve_views
from reactor_runtime.core.fields import FieldInfo, InputField
from reactor_runtime.core.model import (
    ClientDisconnected,
    ReactorEvent,
    SessionEnded,
    SessionStarted,
)
from reactor_runtime.core.values import (
    CommandFailure,
    ConnId,
    InputFrame,
    RequestedStep,
    TrackKind,
)
from reactor_runtime.interface.app import ReactorApp
from reactor_runtime.interface.app.outcome import StepOutcome
from reactor_runtime.interface.app.reactor_app import (
    _REFUSED_SLEEP,
    _fps_is_author_pinned,
    _step_report,
)
from reactor_runtime.interface.app.step_completed import StepCompleted
from reactor_runtime.interface.client import ClientInfo
from reactor_runtime.interface.events.decorators import (
    EVENT_ATTR,
    EventHandler,
    event,
    make_command,
)
from reactor_runtime.interface.events.errors import ApplicationError, CommandError
from reactor_runtime.interface.events.messages import ModelMessage
from reactor_runtime.interface.internal.reactor_core import (
    STEP_SESSION,
    CommandEnvelope,
    Inbound,
    PushEnvelope,
    StepEnvelope,
)
from reactor_runtime.interface.model.contract import ModelContract
from reactor_runtime.interface.tracks import MediaInput, Output
from reactor_runtime.log import get_logger

logger = get_logger(__name__)

NO_OBSERVATION = "no observation"
"""The reason the default ``process_input()`` refuses a step when no capture is complete."""

_BUILTIN_COMMANDS = {"observe": "_observe", "join": "_join"}
"""Each built-in command's name and the ``ReactorRobotApp`` method that handles it."""

_BUILTIN_ATTR = "__robot_builtin__"
"""Marks a handler the robot app generates for a built-in command, with the command's name."""

SYNC_TOLERANCE_MS = 5
"""The default ``sync_tolerance_ms``: how far apart the stamps of one capture may be."""


class ReactorRobotApp(ReactorApp):
    """Base class a robot policy subclasses. Experimental.

    Experimental: this class and its contract, the wire messages included, may
    change in a minor release.

    A subclass is a :class:`~reactor_runtime.ReactorApp` and is declared the
    same way: its media inputs, its ``state:`` class, its ``@event`` handlers
    and its lifecycle hooks build the same contract. Every video input is a
    camera. A policy writes ``generate(obs)``, which takes an
    :class:`Observation` and returns its result, and runs one step per
    observation.

    The robot sends its state as the built-in ``observe`` command,
    ``{capture_time_us, state}``: the state of one capture, stamped with the
    capture's time on the robot's clock, the same stamp the capture's camera
    frames carry. The newest
    :data:`~reactor_runtime.apps.robot.observe.OBSERVE_BUFFER_SIZE` states are
    kept in stamp order for the session; they are dropped, with their counts,
    when a session starts or ends, and the states alone are dropped when the
    last client leaves. Both fields are required: the contract refuses a
    message without them, with a stamp that is not an integer of zero or more,
    or with a state that is not a JSON object, with ``invalid_command``, before
    the handler runs. A subclass that declares its own
    ``observe`` command, or a camera named ``state``, fails when the class is
    defined.

    In a streamed session, each camera has a reader task that takes every
    frame off its track as it arrives, and every ``observe`` state goes with
    them into an :class:`~reactor_runtime.apps.robot.sync.InputSynchronizer`,
    one track per camera plus one for the state. A capture is defined by the
    stamps of the ``sync_reference`` track; every other track joins it with its
    item stamped closest to the reference stamp, at most ``sync_tolerance_ms``
    away, so cameras stamped independently of the state and of each other still
    form one capture. A capture one of whose tracks has nothing to join with
    waits for it, at most ``sync_deadline_ms`` after the capture's reference
    item reached the runtime, as measured on the runtime's clock, never against
    the robot's stamps; then ``on_late`` decides what the capture becomes. The
    readers take every video track's frames, so camera frames reach the policy
    only through the default ``process_input()``: an override that reads a
    camera track itself competes with the readers and gets at most the frames
    they have not taken yet. Tracks that are not video, such as audio, are not
    read by the runtime and stay the subclass's to read. The policy loop then
    runs one step at a time:
    ``process_input()``, ``generate()`` and ``process_output()``, under the
    step lock as on a ``ReactorApp``, and the output and report of each step
    as on a ``ReactorApp``. ``generate()`` runs on a worker thread, so the
    readers keep taking frames meanwhile; command handlers and lifecycle
    hooks still wait for the step to end. An ``observe`` is the exception:
    in a streamed session it runs as soon as it arrives, ahead of the
    commands and events queued before it and without the step lock, as the
    camera frames do, so a state reaches the synchronizer with the frames of
    its capture however long ``generate()`` takes. ``executed`` and
    ``get_robot_status`` change no step either, and run the same way in any
    session. Any of the three sent as a call of a step request keeps its
    place in the queue. An ``end_episode``, a ``reset`` or a ``set_policy_enabled`` that
    turns the policy off still waits for the step to end, but the step's
    actions are not sent once it has arrived: see the ``actions`` message
    below. A stop that lands while
    ``generate()`` runs waits for that call to return before the loop ends,
    so the model is never left running behind a stopped loop.

    A frame that carries no ``capture_time_us`` is refused while
    ``require_stamps`` is on, as it is by default: it is dropped and counted,
    and every connection is told with ``frames_refused``
    (:class:`~reactor_runtime.apps.robot.messages.FramesRefused`), once per
    camera until a frame of that camera carries a stamp again, or the
    session starts or ends, or the last client leaves. The stamps of
    each camera, and of the state, must increase: a frame or state stamped at
    or before the newest one of its track is stale, dropped and counted,
    however far back it is. A robot that connects again may bring a new
    clock, so when the last connection whose role steps leaves, the
    synchronizer, the ``observe`` states held and the cameras refused are
    dropped, and the next robot starts from nothing.

    The default ``process_input()`` takes the newest complete capture not
    used yet and builds its :class:`Observation`; with none, it refuses the
    step with :data:`NO_OBSERVATION` and the loop asks again as soon as a
    frame or a state arrives, or a few milliseconds later at the latest,
    without calling the model. A capture is used at most
    once and never after a newer one: a model slower than the robot skips the
    captures that completed while it ran instead of queueing them, and the
    synchronizer counts them.

    Every connection plays one of the class's ``roles``. A connection takes
    its role with the built-in ``join`` command, ``{role}``, and is answered,
    on that connection only, with ``joined``
    (:class:`~reactor_runtime.apps.robot.roles.Joined`): the role and whether
    it steps. ``join`` is the connection's first command and it is sent once:
    any other command before it is refused with the
    :data:`~reactor_runtime.apps.robot.roles.NOT_JOINED` code, and a second
    ``join`` with :data:`~reactor_runtime.apps.robot.roles.ALREADY_JOINED`,
    the connection keeping its role. A role that is missing or not one of the
    class's is refused with the
    :data:`~reactor_runtime.apps.robot.roles.UNKNOWN_ROLE` code, and the
    connection may join again. The runtime's own connection, which sends a
    session's starting input and relays a LiveKit room's signals, never joins
    and plays ``default_role``. Any number of connections may play the same
    role. A connection's role is dropped when it leaves or the session ends;
    read it with :meth:`role_of`. A subclass that declares its own ``join``
    command fails when the class is defined.

    A command names the roles that may send it with
    :func:`reactor_runtime.apps.robot.event` and
    :func:`reactor_runtime.apps.robot.InputField`, the runtime's own with a
    ``roles`` argument; a command that names none is open to every role. When
    the class is defined it builds its table of the roles that may send each
    command, from its own commands and those it inherits, as its contract
    does: an ``@event`` a subclass re-applies replaces the roles with its own.
    Read it with :meth:`command_roles`. A command that names a role the class
    does not have fails when the class is defined.

    Every command is checked against the sender's role when it is
    dispatched: one the role may not send is answered with the
    :data:`~reactor_runtime.apps.robot.roles.COMMAND_NOT_ALLOWED` code and a
    reason naming the role and the command, and its handler is not called.
    Only a role that steps may send ``observe``, request a step, send a
    command as one of a step request's calls, push frames to a stepped
    session, or stream camera frames into a streamed one; a step request from
    any other role is refused, and its pushed or streamed frames are dropped
    before they reach the synchronizer; so are those of a connection that has
    not joined. Commands with no connection, such as a session's starting
    input, are not checked.

    The policy runs inside episodes
    (:mod:`~reactor_runtime.apps.robot.episodes`), one at a time: a session
    is ``idle`` until an episode starts, ``running`` while it runs, and
    ``ended`` once it ends, until the next one starts or ``reset`` brings it
    back to ``idle``. ``generate()`` is called only while an episode runs; a
    step with none running is refused, as one with no observation is, and
    the captures meanwhile are left to the synchronizer. The built-in
    commands, open to every role, are ``start_episode``, refused with
    :data:`~reactor_runtime.apps.robot.episodes.EPISODE_RUNNING` while one
    runs, ``end_episode``, refused with
    :data:`~reactor_runtime.apps.robot.episodes.NO_EPISODE` while none
    runs, and ``reset``, which ends the running episode, if any, and is
    never refused. The robot leaving ends the running episode: the last
    connection whose role steps leaving, or the last connection of any role.
    However it ends, an episode takes the wait for the robot's ``executed``
    report and the rows reported with it, so the next episode owes none.
    A session starts ``idle``, and its end drops its episodes. Read the
    phase with :meth:`episode_phase`. A subclass that declares its own
    ``start_episode``, ``end_episode`` or ``reset`` command fails when the
    class is defined.

    Two episodes never share an input. When an episode starts, and again
    when it ends, the synchronizer, the history window and the ``observe``
    states held are dropped, and the synchronizer keeps the stamps it saw,
    so a frame or state captured before the boundary that arrives after it
    is stale and dropped. The first observation of an episode is built only
    from what arrived after the previous one ended, or after the explicit
    start, and ``on_late="repeat_last"`` never repeats an item of an
    earlier episode. An episode that a streamed step starts on its own, in
    ``"implicit"`` mode, takes that step's observation as its first. A
    method marked :func:`~reactor_runtime.apps.robot.episode_started` runs
    when an episode starts, before its first ``generate()``, and one marked
    :func:`~reactor_runtime.apps.robot.episode_ended` when it ends, after its
    last step and, when the session ends, before ``@session_ended``; both
    receive the :class:`~reactor_runtime.apps.robot.Episode`. They run on the
    event loop under the step lock, and an error they raise is logged.

    Every connection hears each boundary: ``episode_started``
    (:class:`~reactor_runtime.apps.robot.messages.EpisodeStarted`) once the
    ``episode_started`` hook returned and before the episode's first
    ``actions``, which the ``start_episode`` that started it also gets as its
    reply, and ``episode_ended``
    (:class:`~reactor_runtime.apps.robot.messages.EpisodeEnded`) once the
    ``episode_ended`` hook returned, with how it turned out as its
    ``result`` (``success``, ``failure`` or ``aborted``), what ended it as
    its ``reason`` unless it succeeded, the ``detail`` ``end_episode`` gave,
    the steps it ran and how long it lasted. Each observation names its
    episode in :attr:`Observation.episode`, and each ``actions`` names it
    in ``episode_id``, with the step's number in it as ``episode_step``.

    When the runtime saves step results, every step of the streamed policy
    loop that ran on a capture keeps ``step.json``, what the step did, and
    ``episode.json``, how its episode stood once the step was over, with the
    files ``process_output()`` returned; with ``save_observations`` on, it
    also keeps ``inputs.mp4`` and ``state.json``, what the policy observed:
    the :class:`Observation` the default ``process_input()`` built from the
    capture, even when an override returns another input for ``generate()``.
    :mod:`~reactor_runtime.apps.robot.results` describes each file. These
    names are the class's: a file ``process_output()`` returns under one of
    them is dropped, even when the class builds no file of that name, as
    when ``save_observations`` is off or a file cannot be encoded. A step
    reported with an error keeps no file. Without
    step results, none of these files is built and no frame is encoded,
    whatever ``save_observations`` says.

    Class attributes:
        episodes: Who starts an episode. ``"explicit"``, the default: a
            client, with ``start_episode``; until then the policy does not
            step. ``"implicit"``: the first observation the streamed policy
            loop takes while none runs, or the first step request of a
            stepped session, starts one, so a robot that never sends
            ``start_episode`` still gets its actions. Anything else fails
            when the class is defined.
        max_episode_steps: How many steps of the streamed policy loop an
            episode runs at most. Once the episode's step of that number has
            run and its actions have gone out, the episode ends as
            ``aborted``, ended by ``max_episode_steps``: in ``"explicit"`` mode the policy
            waits for the next ``start_episode``, in ``"implicit"`` mode the
            next observation starts the next episode. Defaults to ``None``,
            no limit. A value that is neither ``None`` nor an ``int`` of at
            least 1 fails when the class is defined.
        save_observations: Whether each saved step result also keeps what the
            policy observed: the camera frames as ``inputs.mp4`` and the
            state as ``state.json``. Defaults to ``False``. The frames are
            encoded with the manifest's ``step_results:`` codec settings,
            after the step lock is released and before the policy
            loop's next step, on a worker thread, so turning it on slows a
            policy loop that runs back to back by the encode. A value that is
            not a ``bool`` fails when the class is defined.
        roles: The roles a connection may play, by name. Defaults to
            :data:`~reactor_runtime.apps.robot.roles.DEFAULT_ROLES`: ``robot``,
            which steps, and ``operator``, which does not. A class that is not
            a non-empty mapping of names to
            :class:`~reactor_runtime.apps.robot.roles.Role` fails when it is
            defined.
        default_role: The role of the runtime's own connection, which never
            joins. Defaults to ``operator``. One that is not a name in
            ``roles`` fails when the class is defined.
        fps: The rate the policy loop runs at, in steps per second, when the
            class declares it: steps start on a fixed grid of ``1 / fps``
            seconds and a step that overruns its slot skips the slots it
            missed. A session end or the last client leaving ends the wait
            for the next slot at once. Left out, steps run back to back, each as soon as an
            observation is ready. As on a ``ReactorApp``, a pinned ``fps``
            is also the rate emitted media plays out at.
        sync_reference: The track whose stamps define the captures: one of
            the class's cameras, or ``state`` for the robot state of the
            ``observe`` messages. Defaults to ``None``: the first camera
            declared, or ``state`` when the class has no camera. Any other
            name fails when the class is defined.
        sync_tolerance_ms: How far, in milliseconds and on either side, the
            stamp of a camera frame or a state may be from the reference
            stamp and still join its capture. Defaults to
            :data:`SYNC_TOLERANCE_MS`; ``0`` asks for equal stamps. Kept to
            whole microseconds. A value that is not a finite number of at
            least 0 fails when the class is defined.
        sync_deadline_ms: How long, in milliseconds after a capture's
            reference item reached the runtime, the capture waits for a camera
            frame or a state that has not arrived. Defaults to ``None``: it
            waits until newer items push it out of the synchronizer, and
            ``on_late`` never applies. Kept to whole microseconds. A value
            that is neither ``None`` nor a finite number of at least 0 fails
            when the class is defined.
        on_late: What a capture does once ``sync_deadline_ms`` has passed
            with tracks still missing.
            ``"repeat_last"`` gives each one the frame or state of the last
            observation again and lists it in :attr:`Observation.repeated`;
            a capture whose late track has nothing to repeat yet in the
            session is dropped. ``"partial"`` leaves the late cameras out of
            ``frames``, and a late state as an empty ``state``, and lists
            them in :attr:`Observation.missing`. ``"drop"``, the default,
            discards the capture. Anything else fails when the class is
            defined.
        require_stamps: Whether a camera frame must carry its
            ``capture_time_us``. Defaults to ``True``: an unstamped frame is
            refused. ``False`` stamps an unstamped frame with when it reached
            the runtime, in microseconds on the runtime's monotonic clock, so
            it only joins frames and states stamped on that clock. A value
            that is not a ``bool`` fails when the class is defined.
        history: How many instants of the past an observation holds, the
            capture's own included. Defaults to ``1``: each camera's frame
            and the state of the capture alone. Above 1, every camera's
            frame becomes a ``(history, H, W, 3)`` array and every key of the
            state a list of ``history`` values, oldest first, the capture's
            last; the instants are ``1 / fps`` apart on the robot's clock,
            counted back from the capture stamp, and each holds the frame or
            state stamped nearest it, the older of two equally near. The
            class keeps the frames and states of about ``history`` periods
            for that, and drops them when the session starts or ends, when
            the last client leaves, when the policy loop stops and when the
            robot leaves. A value that is not an ``int`` of at least
            1, or one above 1 on a class that declares no ``fps``, fails when
            the class is defined.
        history_fill: What the instants before the first frame or state of
            the session hold, while ``history`` is above 1, and those before
            a camera's frames changed size.
            ``"pad_oldest"``, the default, repeats the oldest frame or state
            the window holds in each of them. ``"wait"`` refuses the step
            with :data:`NO_OBSERVATION` until every camera and the state go
            back far enough. Anything else fails when the class is defined.
        views: The cameras that get a view, the output a client watches the
            camera on, by name. Defaults to ``None``: every camera. ``()``
            views none. Each camera viewed gets a video output named
            ``<camera>_view`` (:func:`~reactor_runtime.apps.robot.views.view_name`),
            declared when the class is defined; to a client it is an
            ordinary output, listed in the contract and the schema with the
            class's own, which a client resumes to watch the camera. In a
            streamed session, a camera's reader hands every frame it takes,
            stamped or not, to the camera's view before it goes to the
            synchronizer, and the view emits it with ``drop=True``: the
            reader never waits for the emit, and a view whose emit is slow
            keeps its :data:`~reactor_runtime.apps.robot.loop.VIEW_QUEUE`
            newest frames and drops older ones, so a slow viewer never slows
            the reader or the policy. The runtime encodes each view itself,
            so a viewer's request for a keyframe stops at the runtime and
            never reaches the robot. The views go out together, one chunk
            per tick: a streamed tick emits the newest frame queued for every
            view, at most one tick per frame interval of the fastest camera
            sending, and in a stepped session the n-th frame of every viewed
            camera in a request goes out with the others' before
            ``process_input()`` sees the request
            (:class:`~reactor_runtime.apps.robot.stepped.StepViews`). Each
            chunk plays at the shortest frame interval measured among the
            cameras sending, from consecutive capture stamps
            (:class:`~reactor_runtime.apps.robot.views.ViewPacing`), with
            ``drop=True``. A camera with no interval measured, as at its first
            frames or one slower than one frame per
            :data:`~reactor_runtime.apps.robot.views.MAX_VIEW_INTERVAL_S`,
            sends its frame at once, at that same rate; with no camera
            measured, the chunk plays at the class's ``fps``. Each frame
            carries its capture stamp in its frame metadata,
            ``{"capture_time_us": ...}``, so a viewer knows which capture it
            shows; an unstamped frame carries none. A policy's own media
            outputs share the connection's playout queue and pacing with the
            views. The runner streams no media in a stepped session, so the
            frames a stepped request emits reach no client yet. Frames a
            client pushes between stepped requests, outside any request, may
            join the next observation, but no view shows them. Read the
            outputs with :meth:`view_outputs`. A value that is a string or
            not a collection, or that names a camera the class does not
            have or one camera twice, fails when the class is defined, and
            so does a view whose name is also one of the class's inputs.
            Outputs are registered for the whole process, as every
            :class:`~reactor_runtime.Output` is, so the views a class
            declares stay in the contract of its subclasses even when one
            sets ``views`` to fewer cameras: a base class meant to be
            subclassed with other views sets ``views = ()``.
        trigger: What lets the policy loop take its next observation once a
            step has sent its ``actions``. ``"tick"``, the default: the
            loop's own pace alone. ``"executed"``: the robot's ``executed``
            report for that step's chunk as well, so the next observation
            is taken once the robot has played the chunk. The first step of
            a session does not wait, nor does a step after one that sent no
            chunk, as when ``generate()`` raised; and the wait is dropped
            when the policy loop starts, when the last client leaves and
            when the last connection whose role steps leaves. Anything else
            fails when the class is defined.
        executed_timeout_ms: How long, in milliseconds, a ``trigger =
            "executed"`` loop waits for the report of the chunk it sent,
            counted from when the ``actions`` left. Past it, the loop goes
            on as if the robot had reported nothing: the next observation's
            ``executed_rows`` is ``None``, the chunk's report is ignored if
            it comes later, and ``robot_status`` counts the miss in
            ``executed_timeouts``. ``None``, the default, waits until the
            report comes or the wait is dropped. Ignored with ``"tick"``.
            A value that is neither ``None`` nor a finite number above 0
            fails when the class is defined.
        embodiment: The robot the policy is built for, as an
            :class:`~reactor_runtime.apps.robot.Embodiment`, such as
            :data:`~reactor_runtime.apps.robot.DROID`. Every camera the class
            declares must be one of the embodiment's cameras; the class may
            use fewer of them. Defaults to ``None``: no embodiment, and any
            cameras. A value that is neither ``None`` nor an ``Embodiment``,
            or a camera the embodiment does not have, fails when the class is
            defined. The ``capture_time_us`` of ``observe`` names it in the
            schema as ``x-reactor-embodiment``.
        horizon: How many rows each chunk of actions holds, or ``None`` (the
            default) for any number. A step whose ``generate()`` returns
            :class:`Actions` with another number of rows fails with a
            ``ValueError``, as one that raises does. With an ``actions`` type,
            the ``actions`` message shows it in the schema. A value that is
            neither ``None`` nor an ``int`` of at least 1 fails when the class
            is defined.

    Two annotations declare the data a policy reads and returns, as ``media``
    declares its cameras:

    - ``proprio: SomeProprio`` names the robot state, a
      :class:`~reactor_runtime.apps.robot.Proprio` subclass. Each of its
      fields is a parameter of the class's ``observe`` command, next to
      ``capture_time_us``, so the contract refuses a state that breaks the
      type with ``invalid_command`` and the schema shows it; ``generate()``
      reads it as ``obs.proprio``.
    - ``actions: SomeActions`` names the chunk, an
      :class:`~reactor_runtime.apps.robot.ActionChunk` subclass with at least
      one field and a ``period_ms``. The class's ``actions`` message shows its
      column layout in the schema, and a step whose ``generate()`` returns
      anything but an instance of that exact type, a subclass included, fails
      with a ``TypeError``.

    Either annotation naming another type fails when the class is defined.

    After ``process_output()`` returns, a step whose ``generate()`` returned
    :class:`Actions` sends an ``actions`` message
    (:class:`~reactor_runtime.apps.robot.messages.ActionsMessage`) to every
    connection, stamped with the step and the ``capture_time_us`` of its
    observation and with its episode, before the step's media and report.
    Actions whose episode is no longer running when they would leave are
    not sent: no chunk of an episode that ended reaches a client. Nor are
    the actions of a step that was running when an ``end_episode``, a
    ``reset`` or a ``set_policy_enabled`` turning the policy off arrived from
    a sender whose role may send it: the command waits for the step, but the
    robot gets no chunk after it asked to stop. Such a step is logged, and
    ``robot_status`` leaves it out of its counts: a stop is a normal end, and
    the steps it leaves without a chunk are expected, not faults. This
    delivery is the class's own: ``process_output()`` cannot replace or
    suppress it, only add to it. Actions whose ``extra`` cannot be written as
    strict JSON, which has no NaN or infinity, are not sent; the step is
    answered with ``actions_failed`` instead, with the
    :data:`~reactor_runtime.apps.robot.messages.INVALID_ACTIONS` code, and
    reported with its reason. Every step that ran is reported with :meth:`complete_step`, as on a
    ``ReactorApp``.

    When ``generate()`` raises, the default ``process_output()`` sends
    ``actions_failed``
    (:class:`~reactor_runtime.apps.robot.messages.ActionsFailed`) with the
    step, the capture stamp, and the ``code`` and ``reason``
    :meth:`step_failure` gives for the error, reports the step with that
    reason, and the loop goes on with the next observation. The error itself,
    with its traceback, goes to the runtime's log only: its text can name
    paths, shapes or other internal details no client should see.

    The class tells its clients how the session goes with ``robot_status``
    (:class:`~reactor_runtime.apps.robot.status.RobotStatus`): the steps run,
    the connections per role, the synchronizer's and the ``observe``
    messages' counts, the frames refused, the steps answered with
    ``actions_failed``, the
    ``executed`` waits that timed out, whether the
    policy is on, and the latency from a capture on the robot to its
    ``actions`` leaving the runtime, as its median and 95th percentile over the newest
    :data:`~reactor_runtime.apps.robot.status.LATENCY_WINDOW`
    steps. Counts run from the start of the session. A connection gets one
    right after its ``joined``; every connection gets one when a connection
    joins or leaves and the connections per role change, when the cameras
    refused, whether its clock offset is known or whether the policy is on
    change, and once every
    :data:`~reactor_runtime.apps.robot.status.STATUS_INTERVAL_S` while the
    streamed policy loop runs; the built-in ``get_robot_status`` command,
    open to every role, is answered with one, to the sender only. Read it
    with :meth:`robot_status`.

    The latency spans the robot's clock and the runtime's, so it needs the
    offset between them, which a role that steps reports with the built-in
    ``clock_offset`` command, ``{offset_us}``: the runtime's clock minus the
    robot's, in microseconds, measured against the ``runtime_time_us`` of a
    ``robot_status``. The contract refuses one that is not an
    integer with ``invalid_command``.
    Until one is reported, and again after the session ends or the last
    connection whose role steps leaves, the latency is ``null``: the robot
    that connects next reports the offset of its own clock. Each ``actions`` message carries
    its own step's latency as ``capture_to_action_ms``, ``null`` the same
    way. A subclass that declares its own ``clock_offset`` or
    ``get_robot_status`` command fails when the class is defined.

    The robot reports how many rows of a chunk it played with the built-in
    ``executed`` command, ``{step, rows}``: the step of the ``actions``
    message and the rows played, from the first. Only a role that steps may
    send it; one from any other role is refused with ``command_not_allowed``
    and logged, and neither ends a wait nor reaches an observation. A
    report counts only for the newest chunk sent; one for any other step is
    ignored. The rows of a report that counts reach the next observation as
    :attr:`Observation.executed_rows`, whatever ``trigger`` says, and with
    ``trigger = "executed"`` the report is what lets that observation be
    taken. One whose ``step`` or ``rows`` is not an integer of at least 0 is
    refused with the
    :data:`~reactor_runtime.apps.robot.executed.INVALID_EXECUTED` code. A
    subclass that declares its own ``executed`` command fails when the class
    is defined.

    An operator turns the policy off and on with the built-in
    ``set_policy_enabled`` command, ``{enabled}``, which only the roles that
    do not step may send. While it is off, a streamed session's policy loop
    takes no observation and calls no ``generate()``, so no ``actions`` go
    out; the readers keep taking frames, and the captures that complete
    meanwhile are skipped, so the first step once it is on again observes the
    newest capture. The step running when it is turned off ends, and its
    actions are not sent. Turning it off also drops the wait for an ``executed`` report and
    the rows held for the next observation: the chunk in flight is not
    awaited once the policy is on again. The policy is on when a session
    starts and again when it ends; ``robot_status`` carries it as
    ``policy_enabled`` and goes to every connection when it changes. One whose
    ``enabled`` is not a boolean is refused with the
    :data:`~reactor_runtime.apps.robot.status.INVALID_POLICY_ENABLED` code. A
    stepped session's steps are not affected. A subclass that declares its
    own ``set_policy_enabled`` command fails when the class is defined.

    A stepped session runs the three hooks once per request, as on a
    ``ReactorApp``. Each request carries one capture: a frame per camera,
    stamped as the streamed frames are, and its state as an ``observe`` call
    among the request's calls. The default ``process_input()`` builds the
    :class:`Observation` from it with no synchronizer and nothing to wait
    for, and checks its stamps as the streamed loop does: an unstamped frame
    while ``require_stamps`` is on, a camera or a state stamped further than
    ``sync_tolerance_ms`` from the ``sync_reference`` stamp, and a capture
    stamped at or before the previous step's refuse the request with a
    reason that says which. The previous step's stamp is forgotten when the
    last connection whose role steps leaves, as the robot that connects next
    may bring a new clock.
    ``sync_deadline_ms`` and ``on_late`` do not apply: a request that lacks
    a camera's frame or a state is refused. Every accepted step counts in
    :attr:`Observation.step` and in its episode, as a streamed step does.

    A stepped step's actions go out with the same fields as a streamed
    step's ``actions`` message, and under the same rules: none for an episode
    that ended, ``actions_failed`` for an ``extra`` that is not JSON, and the
    delivery is the class's own. The connection that requested the step
    reads them in the step's result, whose ``data`` is the ``actions``
    message's ``data`` object
    (:func:`~reactor_runtime.apps.robot.messages.actions_data`); a ``data``
    that ``process_output()`` returned is replaced by it. Every other
    connection, such as an operator's, gets the ``actions`` message itself.
    When ``generate()`` raises, the requester's result fails with the reason,
    every other connection gets ``actions_failed``, and the session takes the
    next request. A stepped step's actions are not awaited for an
    ``executed`` report.
    """

    episodes: ClassVar[EpisodeMode] = "explicit"
    max_episode_steps: ClassVar[int | None] = None
    save_observations: ClassVar[bool] = False
    roles: ClassVar[Mapping[str, Role]] = DEFAULT_ROLES
    default_role: ClassVar[str] = OPERATOR
    sync_reference: ClassVar[str | None] = None
    sync_tolerance_ms: ClassVar[float] = SYNC_TOLERANCE_MS
    sync_deadline_ms: ClassVar[float | None] = None
    on_late: ClassVar[OnLate] = "drop"
    require_stamps: ClassVar[bool] = True
    history: ClassVar[int] = 1
    history_fill: ClassVar[HistoryFill] = "pad_oldest"
    views: ClassVar[Collection[str] | None] = None
    __robot_views__: ClassVar[Mapping[str, type[Output]]] = MappingProxyType({})
    trigger: ClassVar[Trigger] = "tick"
    executed_timeout_ms: ClassVar[float | None] = None
    embodiment: ClassVar[Embodiment | None] = None
    horizon: ClassVar[int | None] = None
    __robot_proprio__: ClassVar[type[Proprio] | None] = None
    __robot_actions__: ClassVar[type[ActionChunk] | None] = None
    __robot_actions_message__: ClassVar[type[ActionsMessage]] = ActionsMessage
    __robot_command_roles__: ClassVar[Mapping[str, frozenset[str]]]
    __robot_episode_hooks__: ClassVar[Mapping[str, Callable[..., Any]]]

    _observed: ObserveBuffer
    _episodes: EpisodeLifecycle
    _roles: dict[ConnId, str]
    _sync: InputSynchronizer
    _history: HistoryWindow | None
    _cameras: tuple[str, ...]
    _unstamped: int
    _refusing: set[str]
    _policy_steps: int
    _pushed: asyncio.Event
    """Set when a frame or a state goes into the synchronizer, waking a refused loop."""
    _gate_dropped: asyncio.Event
    """Set when the live gate drops, waking a loop that waits for its next slot."""
    _capture: _StepCapture | None
    _observation: Observation | None
    """The observation the default ``process_input()`` built for the running step, if it ran."""
    _requested: RequestedCapture | None
    _requested_last_us: int | None
    _requester: ConnId | None
    _actions_failed: int
    _stops: dict[int, float]
    """The stop commands queued and not handled yet, by envelope identity, with their arrival."""
    _executed_timeouts: int
    _latency: LatencyWindow
    _clock_offset_us: int | None
    _status_base: SyncStats
    _status_key: tuple[Any, ...] | None
    _status_to: ConnId | None
    _views: ViewEmitter | None
    _step_views: StepViews
    _reports: ExecutedReports
    _policy_on: asyncio.Event

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Build the contract as a ``ReactorApp`` does, then keep the built-in commands.

        A subclass ``@event`` named after a built-in command (``observe``,
        ``join``) on a method of another name is already a duplicate command;
        one on the built-in's own method name would be taken as an override,
        so it is refused here.

        Raises:
            TypeError: The subclass rebinds a built-in command, names a
                camera after the state track, or declares a camera its
                ``embodiment`` does not have.
        """
        cls.__robot_proprio__ = _resolve_proprio(cls)
        _stamp_observe(cls)
        _check_horizon(cls.__qualname__, cls.horizon)
        chunk = _resolve_chunk(cls)
        parent_message = cls.__robot_actions_message__
        if chunk is not None and (
            chunk is not cls.__robot_actions__ or cls.horizon != parent_message.__robot_horizon__
        ):
            cls.__robot_actions_message__ = actions_message(chunk, cls.horizon)
        cls.__robot_actions__ = chunk
        super().__init_subclass__(**kwargs)
        commands = ModelContract.of(cls).commands
        for name, attribute in _BUILTIN_COMMANDS.items():
            command = commands.get(name)
            if command is None or (
                command.handler is not ReactorRobotApp.__dict__[attribute]
                and getattr(command.handler, _BUILTIN_ATTR, None) != name
            ):
                raise TypeError(
                    f"{cls.__qualname__} rebinds the {name} command. A ReactorRobotApp "
                    f"provides {name} as a built-in command; a subclass cannot declare "
                    f"its own."
                )
        cameras = _camera_names(cls)
        if STATE_TRACK in cameras:
            raise TypeError(
                f"{cls.__qualname__} declares a camera named {STATE_TRACK!r}, the name the "
                "robot state takes in each observation; rename the camera"
            )
        check_embodiment(cls.__qualname__, cls.embodiment, cameras)
        _check_sync(cls.__qualname__, cameras, cls.sync_reference, cls.sync_tolerance_ms)
        _check_late(cls.__qualname__, cls.sync_deadline_ms, cls.on_late)
        if not isinstance(cls.require_stamps, bool):
            raise TypeError(
                f"{cls.__qualname__}.require_stamps must be True or False, "
                f"got {cls.require_stamps!r}"
            )
        _check_history(cls.__qualname__, cls.history, cls.history_fill, _fps_is_author_pinned(cls))
        if not isinstance(cls.trigger, str) or cls.trigger not in TRIGGERS:
            raise TypeError(
                f"{cls.__qualname__}.trigger must be one of {', '.join(TRIGGERS)}, "
                f"got {cls.trigger!r}"
            )
        check_executed_timeout(cls.__qualname__, cls.executed_timeout_ms)
        if not isinstance(cls.episodes, str) or cls.episodes not in EPISODE_MODES:
            raise TypeError(
                f"{cls.__qualname__}.episodes must be one of {', '.join(EPISODE_MODES)}, "
                f"got {cls.episodes!r}"
            )
        _check_results(cls.__qualname__, cls.max_episode_steps, cls.save_observations)
        check_roles(cls.__qualname__, cls.roles, cls.default_role)
        cls.__robot_command_roles__ = _command_roles(cls, cls.roles)
        cls.__robot_views__ = declare_views(
            cls, resolve_views(cls.__qualname__, cameras, cls.views), _input_names(cls)
        )
        cls.__robot_episode_hooks__ = episode_hooks(cls)

    @classmethod
    def view_outputs(cls) -> Mapping[str, type[Output]]:
        """Return the output class of each camera's view, by camera name.

        One entry per camera the class's ``views`` names, in the order the
        cameras are declared; each class holds the one video track
        ``<camera>_view``. Empty when the class views no camera.
        """
        return cls.__robot_views__

    @classmethod
    def command_roles(cls) -> Mapping[str, frozenset[str]]:
        """Return the names of the roles that may send each command, by command name.

        Every command of the class's contract has an entry: the roles its
        ``@event`` or its state field named, or every role in :attr:`roles`
        when it named none. ``observe``, ``clock_offset`` and ``executed`` map
        to the roles that step, and ``set_policy_enabled`` to the roles that
        do not.
        """
        return cls.__robot_command_roles__

    def _on_loop_ready(self) -> None:
        """Create the loop-bound roles, episodes, observe buffer, synchronizer and policy switch."""
        super()._on_loop_ready()
        self._roles = {}
        self._episodes = EpisodeLifecycle()
        self._observed = ObserveBuffer()
        self._cameras = _camera_names(type(self))
        self._sync = InputSynchronizer(
            tracks=self._cameras,
            data_tracks=(STATE_TRACK,),
            reference=self.sync_reference,
            tolerance_us=_tolerance_us(self.sync_tolerance_ms),
            deadline_us=(
                None if self.sync_deadline_ms is None else _tolerance_us(self.sync_deadline_ms)
            ),
            on_late=self.on_late,
            check_stamps=True,
        )
        self._history = self._new_history()
        self._unstamped = 0
        self._refusing = set()
        self._policy_steps = 0
        self._pushed = asyncio.Event()
        self._gate_dropped = asyncio.Event()
        self._observing: set[asyncio.Task[None]] = set()
        self._capture = None
        self._observation = None
        self._requested = None
        self._requested_last_us = None
        self._requester = None
        self._actions_failed = 0
        self._stops = {}
        self._executed_timeouts = 0
        self._latency = LatencyWindow()
        self._clock_offset_us = None
        self._status_base = self._sync.stats()
        self._status_key = None
        self._status_to = None
        self._views = None
        self._step_views = StepViews(self.view_outputs(), self._emit_views)
        self._reports = ExecutedReports(
            None if self.executed_timeout_ms is None else self.executed_timeout_ms / 1000.0
        )
        self._policy_on = asyncio.Event()
        self._policy_on.set()

    def _update_live(self) -> None:
        """Reconcile the live gate as a ``ReactorApp`` does, waking the policy loop on a drop."""
        drops = self._gate_drops
        super()._update_live()
        if self._gate_drops != drops:
            self._gate_dropped.set()

    async def process_input(self) -> Any:
        """Return the observation of the newest complete capture not used yet.

        The observation holds each camera's frame, as an ``(H, W, 3)`` ``uint8``
        array, and the state the capture joined. Its ``step`` is the number of
        steps the session ran before it, its ``capture_time_us`` is the stamp
        of the ``sync_reference`` track, and its ``skew_us`` gives, for every
        camera, its frame's stamp minus that stamp: zero for a frame stamped
        exactly with it, never more than ``sync_tolerance_ms`` either way for a
        frame that joined in time. A capture handed out past
        ``sync_deadline_ms`` lists its late tracks, camera names or ``state``,
        in ``repeated`` or ``missing`` as ``on_late`` says; a repeated camera's
        skew is that of the frame repeated, and a missing one has none. With
        ``history`` above 1, each frame is a ``(history, H, W, 3)`` array and
        each state key a list of ``history`` values, oldest first, the
        capture's last; ``skew_us``, ``repeated`` and ``missing`` describe the
        capture's own instant. Its ``executed_rows`` holds the robot's
        ``executed`` report for the newest chunk sent, if one came in and no
        earlier observation took it. Its ``episode`` is the running episode or,
        in ``"implicit"`` mode with none running, the one this observation's
        step starts. Override to shape the observation; call ``super()`` to
        take the capture. In a streamed session the camera readers take every
        video frame as it arrives, so camera frames reach the policy only
        through ``super()``: an override that reads ``self.media.<camera>``
        itself competes with the readers and gets at most the frames they have
        not taken yet. Tracks that are not video, such as audio, stay the
        override's to read.

        In a stepped session the capture is the request's: each camera's
        newest frame, from the request or pushed since the last step, and the
        ``observe`` state stamped nearest the reference stamp. The
        observation has the same fields as a streamed one; ``repeated`` and
        ``missing`` are always empty. With ``history`` above 1, every earlier
        stamped frame the request carries joins each camera's window under its
        own stamp, so a request with the frames since the previous one fills
        the window with them; an earlier frame with no stamp is left out. The
        ``joined`` answer gives a client the ``history`` and the period it
        spaces those frames by.

        Returns:
            The :class:`Observation`. An override returns whatever its
            ``generate()`` takes.

        Raises:
            ApplicationError: :data:`NO_OBSERVATION`, when no capture newer
                than the last one used has every camera's frame and its state.
                The step is refused and nothing is taken. Also when
                ``history_fill`` is ``"wait"`` and the newest capture's window
                reaches back before what the session holds; that capture is
                then used up. In a stepped session, :data:`NO_OBSERVATION`
                followed by the cameras that have no frame, or by the missing
                robot state, leaving the frames and states held; or the reason
                a stamp rule refused the capture, whose frames are then used
                up.
        """
        if self._stepped:
            return self._requested_observation()
        taken = self._sync.take()
        if taken is None:
            raise ApplicationError(NO_OBSERVATION)
        frames: dict[str, _Received] = dict(taken.frames)
        state: _Received | None = taken.data.get(STATE_TRACK)
        parts = {**frames} if state is None else {**frames, STATE_TRACK: state}
        observed_frames: dict[str, np.ndarray] = {
            name: part.item.data for name, part in frames.items()
        }
        observed_state: Mapping[str, Any] = {} if state is None else state.item
        proprio = self._typed_proprio(observed_state)
        if self._history is not None:
            windows = _windows(self._history, taken.capture_time_us, taken.skew_us, parts)
            if windows is None:
                raise ApplicationError(NO_OBSERVATION)
            observed_frames = {name: np.stack(windows[name]) for name in observed_frames}
            if state is not None:
                observed_state = _stack_states(windows[STATE_TRACK])
                proprio = self._typed_proprio_window(windows[STATE_TRACK])
        self._capture = _StepCapture(
            step=self._policy_steps,
            capture_time_us=taken.capture_time_us,
            received_at=min(part.at for name, part in parts.items() if name not in taken.repeated),
        )
        episode = self._step_episode()
        self._observation = Observation(
            step=self._policy_steps,
            capture_time_us=taken.capture_time_us,
            frames=observed_frames,
            state=observed_state,
            task=None if episode is None else episode.task,
            skew_us={name: taken.skew_us[name] for name in frames},
            repeated=taken.repeated,
            missing=taken.missing,
            executed_rows=self._reports.take_rows(),
            episode=episode,
            proprio=proprio,
        )
        return self._observation

    def _generate(self, input: Any) -> StepOutcome:
        """Call ``generate()``, and fail a step whose actions break the class's declarations.

        A class that declares an ``actions`` type promises its chunks have
        exactly those columns, so a ``generate()`` that returns other
        :class:`Actions`, an instance of a subclass included, fails its step
        with a ``TypeError``. A class with a ``horizon`` promises that many
        rows, so a chunk with another number fails its step with a
        ``ValueError``. Either fails as a ``generate()`` that raises does, and
        the robot gets ``actions_failed`` with the
        :data:`~reactor_runtime.apps.robot.messages.INVALID_ACTIONS` code.
        """
        outcome = super()._generate(input)
        result = outcome.result
        if outcome.error is not None or not isinstance(result, Actions):
            return outcome
        cls = type(self)
        declared = cls.__robot_actions__
        error: Exception | None = None
        if declared is not None and type(result) is not declared:
            error = _ActionsTypeError(
                f"generate() returned {type(result).__name__}, but {cls.__qualname__} "
                f"declares actions: {declared.__name__}"
            )
        elif cls.horizon is not None and result.chunk.shape[0] != cls.horizon:
            error = _ActionsValueError(
                f"generate() returned a chunk of {result.chunk.shape[0]} rows, but "
                f"{cls.__qualname__}.horizon is {cls.horizon}"
            )
        if error is not None:
            return StepOutcome(error=error, elapsed=outcome.elapsed)
        return outcome

    def _typed_proprio(self, state: Mapping[str, Any] | None) -> Proprio | None:
        """Return *state* as the class's ``proprio`` type, or ``None`` without one or a state."""
        proprio = type(self).__robot_proprio__
        if proprio is None or not state:
            return None
        return proprio(**state)

    def _typed_proprio_window(self, states: Sequence[Any]) -> tuple[Proprio | None, ...] | None:
        """Return each state of a history window as the class's ``proprio`` type, oldest first.

        An instant without a state is ``None``. The result is ``None`` when the
        class declares no ``proprio`` type.
        """
        if type(self).__robot_proprio__ is None:
            return None
        return tuple(self._typed_proprio(state) for state in states)

    def _requested_observation(self) -> Observation:
        """Build the observation of a stepped step from the frames and states its request left.

        Every frame a camera holds is read: the newest is the capture's, and
        with ``history`` above 1 each earlier one stamped before it joins the
        history window under its own stamp, so a request that carries the
        frames since the previous one fills the window with them. An earlier
        frame with no stamp is left out of the window. The capture is kept in
        :attr:`_requested` until the step is accepted, except one a ``"wait"``
        history window takes in and refuses, which is committed at once.

        Raises:
            ApplicationError: :data:`NO_OBSERVATION` with the cameras that hold
                no frame, with the missing robot state, or alone for a
                ``"wait"`` window; or the reason the capture breaks a stamp
                rule.
        """
        buffers = {name: self._input_buffers[name] for name in self._cameras}
        empty = [name for name, buffer in buffers.items() if buffer.available == 0]
        if empty:
            raise ApplicationError(
                f"{NO_OBSERVATION}: no frame on camera {', '.join(map(repr, empty))}"
            )
        states = self._observed.entries()
        if not states:
            raise ApplicationError(
                f"{NO_OBSERVATION}: no robot state; send the capture's state with an observe "
                "call in the request"
            )
        frames: dict[str, InputFrame] = {}
        earlier: dict[str, list[InputFrame]] = {}
        for name, buffer in buffers.items():
            read = buffer.try_read(max(1, buffer.available))
            if not read:
                raise ApplicationError(f"{NO_OBSERVATION}: no frame on camera {name!r}")
            frames[name] = read[-1]
            earlier[name] = read[:-1]
        now = time.monotonic()
        try:
            capture = requested_capture(
                frames,
                states,
                reference=self._sync.reference,
                tolerance_us=_tolerance_us(self.sync_tolerance_ms),
                require_stamps=self.require_stamps,
                last_us=self._requested_last_us,
                now_us=round(now * 1_000_000),
            )
        except CaptureRefused as refused:
            if refused.unstamped is not None:
                self._unstamped += 1
            logger.debug("requested capture refused", reason=str(refused))
            raise ApplicationError(str(refused)) from None
        observed_frames: dict[str, np.ndarray] = {
            name: frame.data for name, frame in capture.frames.items()
        }
        observed_state: Mapping[str, Any] = capture.state.state
        proprio = self._typed_proprio(observed_state)
        if self._history is not None:
            for name, older in earlier.items():
                newest_us = capture.capture_time_us + capture.skew_us[name]
                for frame in older:
                    if frame.capture_time_us is not None and frame.capture_time_us < newest_us:
                        self._history.push(name, frame.capture_time_us, frame.data)
            # The states the request carried before its capture's fill the
            # state track's window, as the earlier frames fill the cameras'.
            for held in states:
                if held.capture_time_us < capture.state.capture_time_us:
                    self._history.push(STATE_TRACK, held.capture_time_us, held.state)
            parts: dict[str, _Received] = {
                name: _Received(frame, now) for name, frame in capture.frames.items()
            }
            parts[STATE_TRACK] = _Received(capture.state.state, capture.state.received_at)
            for name, part in parts.items():
                item = part.item if name == STATE_TRACK else part.item.data
                self._history.push(name, capture.capture_time_us + capture.skew_us[name], item)
            windows = _windows(self._history, capture.capture_time_us, capture.skew_us, parts)
            if windows is None:
                # The window holds this capture now, so it is used up as a streamed one is.
                self._requested = capture
                self._take_requested()
                raise ApplicationError(NO_OBSERVATION)
            observed_frames = {name: np.stack(windows[name]) for name in observed_frames}
            observed_state = _stack_states(windows[STATE_TRACK])
            proprio = self._typed_proprio_window(windows[STATE_TRACK])
        self._requested = capture
        episode = self._step_episode()
        self._observation = Observation(
            step=self._policy_steps,
            capture_time_us=capture.capture_time_us,
            frames=observed_frames,
            state=observed_state,
            task=None if episode is None else episode.task,
            skew_us={name: capture.skew_us[name] for name in capture.frames},
            episode=episode,
            proprio=proprio,
        )
        return self._observation

    async def _run_requested_step(self, request: StepEnvelope) -> None:
        """Write a step request's frames, show them on the views and run its step.

        The request's frames are emitted on their cameras' views before
        ``process_input()`` runs, refused step or not
        (:class:`~reactor_runtime.apps.robot.stepped.StepViews`). An accepted
        step also counts as one of the session's policy steps and one of its
        episode's. The capture the default ``process_input()``
        took becomes the one the next request's stamp must follow; a refused
        step leaves the previous one in place, unless its capture filled a
        ``"wait"`` history window, which uses it up.

        As a streamed step does, a step that reaches ``max_episode_steps`` ends
        its episode, and with step results on, the step result holds
        ``step.json``, ``episode.json`` and, with ``save_observations``, what
        the step observed.

        Once ``process_output()`` returned, a step whose ``generate()``
        returned :class:`Actions` is reported with the ``actions`` message's
        fields as its ``data``, which the requester reads in the step's
        result, and every other connection gets the ``actions`` message
        itself. Once the actions went out, the step succeeds for the requester
        too: data or an error ``process_output()`` returned is logged and
        dropped.
        """
        async with self._step_lock:
            session = self._sessions_started
            arrived_at = time.monotonic()
            written: dict[str, list[InputFrame]] = {}
            for track, frames in request.media_input.items():
                buffer = self._input_buffers.get(track)
                if buffer is not None:
                    for decode in frames:
                        frame = decode()
                        buffer.push(frame, request.conn_id, session)
                        written.setdefault(track, []).append(frame)
            await self._step_views.emit(written, arrived_at)
            self._requested = None
            self._observation = None
            try:
                input = await self.process_input()
            except ApplicationError as refused:
                self._requested = None
                self._refuse_step(request, session, str(refused) or type(refused).__name__)
                return
            requested = self._take_requested()
            step = self._policy_steps
            self._policy_steps += 1
            episode = episode_step = 0
            if self._episodes.running:
                episode_step = self._episodes.count_step()
                episode = self._episodes.started
            self._steps_accepted += 1
            accepted = RequestedStep(
                request.conn_id,
                request.request_id,
                self._steps_accepted,
                max_message_size=request.max_message_size,
                stream_generation=request.stream_generation,
            )
            if requested is not None:
                self._capture = _StepCapture(
                    step,
                    requested.capture_time_us,
                    min(arrived_at, requested.state.received_at),
                    episode,
                    episode_step,
                )
            elif isinstance(input, Observation):
                self._capture = _StepCapture(
                    input.step, input.capture_time_us, arrived_at, episode, episode_step
                )
            self._requester = request.conn_id
            try:
                outcome = self._generate(input)
                returned = await self.process_output(outcome)
                undelivered, message = await self._deliver_actions(outcome)
                # As in a streamed step: the episode ends at its step limit,
                # and the step result keeps what the step did.
                if (
                    self.max_episode_steps is not None
                    and self._episodes.running
                    and self._episodes.steps >= self.max_episode_steps
                ):
                    await self._finish_episode("max_episode_steps")
                saved = (
                    None
                    if undelivered is not None or not self._step_results.enabled
                    else self._saved_step(outcome, input, message)
                )
            finally:
                self._capture = None
                self._observation = None
                self._requester = None
        report = _step_report(returned, outcome)
        if undelivered is not None:
            report = replace(report, error=undelivered)
        elif message is not None:
            if report.error is not None:
                # Everyone else already has these actions; the requester must
                # read the same ones, so the step reports success.
                logger.warning(
                    "step error from process_output() dropped: the step's actions went out",
                    step=message.step,
                    error=report.error,
                )
                report = replace(report, error=None)
            if report.data is not None:
                logger.warning(
                    "step data from process_output() replaced by the step's actions",
                    step=message.step,
                )
            report = replace(report, data=actions_data(message))
        if self._step_results.enabled and report.error is None:
            # The class's file names are its own, whether or not it built each one.
            kept = {name: data for name, data in report.files.items() if name not in ROBOT_FILES}
            generated = {} if saved is None else await self._step_files(saved)
            report = replace(report, files={**kept, **generated})
        report, files = await self._take_returned_files(report)
        self._report_step(report, session, request=accepted, files=files)

    def _take_requested(self) -> RequestedCapture | None:
        """Commit the capture an accepted stepped step took: keep its stamp, consume its state.

        The states stamped at or before the one the step took are dropped, so
        a later request never joins a state an earlier step already used; a
        refused step keeps them for the next request.

        Returns:
            The capture, or ``None`` when ``process_input()`` took none, as an
            override that does not call ``super()``.
        """
        capture, self._requested = self._requested, None
        if capture is None:
            return None
        self._requested_last_us = capture.capture_time_us
        self._observed.consume(capture.state.capture_time_us)
        return capture

    async def process_output(self, outcome: StepOutcome, /) -> Output | StepCompleted | None:
        """Turn what ``generate()`` did into what the client receives.

        :class:`Actions` emit no media; the class sends them as the
        ``actions`` message once this method returns, whatever it returns,
        and in a stepped session also as the ``data`` of the step's result.
        When ``generate()`` raised, the error is logged with its traceback,
        ``actions_failed`` is sent to every connection with the step, the
        capture stamp, and the ``code`` and ``reason`` :meth:`step_failure`
        gives for the error, and the step is reported with that reason; the
        policy loop goes on with the next observation. In a stepped session
        ``actions_failed`` goes to every connection but the requester, whose
        step result fails with the same reason, and the session takes the
        next request. Any other result is read as on a
        ``ReactorApp``.

        Override to add effects or recover differently; an override that
        handles ``outcome.error`` itself sends its own messages, and one that
        re-raises ends the model loop, as on a ``ReactorApp``.

        Returns:
            ``None`` for :class:`Actions`, a :class:`StepCompleted` holding the
            error for a failed ``generate()``, otherwise what
            :meth:`ReactorApp.process_output` returns. The error of the
            :class:`StepCompleted` is the client's ``reason``, never the
            exception's text.

        Raises:
            Exception: The error ``generate()`` raised, when the step has no
                capture to answer: its input was not an :class:`Observation`.
        """
        if outcome.error is None and isinstance(outcome.result, Actions):
            return None
        capture = self._capture
        if outcome.error is not None and capture is not None:
            failure = self._step_failure(outcome.error)
            logger.warning(
                "generate failed",
                step=capture.step,
                capture_time_us=capture.capture_time_us,
                code=failure.code,
                exc_info=outcome.error,
            )
            self._actions_failed += 1
            await self._send_step_message(
                ActionsFailed(
                    step=capture.step,
                    capture_time_us=capture.capture_time_us,
                    code=failure.code,
                    reason=failure.message,
                )
            )
            return StepCompleted(error=failure.message)
        return await super().process_output(outcome)

    def step_failure(self, error: Exception, /) -> StepFailure:
        """Return the code and the message ``actions_failed`` sends clients for a failed step.

        Called on the event loop when ``generate()`` raised *error*, or when
        the actions it returned break the class's ``actions`` type or
        ``horizon``. The default gives
        :data:`~reactor_runtime.apps.robot.messages.INVALID_ACTIONS` for an
        :class:`~reactor_runtime.apps.robot.types.InvalidActionsError`, as
        when :class:`Actions` refuses a malformed chunk or ``extra`` or the
        actions break the class's declarations, and
        :data:`~reactor_runtime.apps.robot.messages.STEP_FAILED` for any
        other error, each with a fixed message. Override to give the class's
        own exceptions a code and a message of their own, and call
        ``super()`` for the rest::

            def step_failure(self, error: Exception, /) -> StepFailure:
                if isinstance(error, GripperTimeoutError):
                    return StepFailure("gripper_timeout", "The gripper did not answer in time.")
                return super().step_failure(error)

        Whatever it returns goes to every connection, so the message must
        not hold the exception's text. An override that raises, or returns
        anything but a :class:`~reactor_runtime.apps.robot.messages.StepFailure`
        of two strings, is logged, and the default is sent instead.

        Args:
            error: The exception the step failed with.

        Returns:
            The :class:`~reactor_runtime.apps.robot.messages.StepFailure`.
        """
        if isinstance(error, InvalidActionsError):
            return StepFailure(INVALID_ACTIONS, _INVALID_ACTIONS_MESSAGE)
        return StepFailure(STEP_FAILED, "The policy failed on this step.")

    def _step_failure(self, error: Exception) -> StepFailure:
        """Return :meth:`step_failure` for *error*, or the default when it breaks its contract."""
        try:
            failure = self.step_failure(error)
        except Exception:
            logger.exception("step_failure raised; actions_failed carries the default")
        else:
            if (
                isinstance(failure, StepFailure)
                and isinstance(failure.code, str)
                and isinstance(failure.message, str)
            ):
                return failure
            logger.error(
                "step_failure returned no StepFailure; actions_failed carries the default",
                returned=type(failure).__name__,
            )
        return ReactorRobotApp.step_failure(self, error)

    async def _send_step_message(self, message: ModelMessage) -> None:
        """Send what the running step did to every connection, the requester of a stepped one aside.

        A stepped step's requester reads the same outcome in the step's result.
        """
        if self._requester is None:
            await self.send(message)
        else:
            send_to_others(self._out_addressed, self._clients, self._requester, message)

    @event(
        name="observe",
        description=(
            "Send the robot state of one capture, stamped with the capture's time on "
            "the robot's monotonic clock."
        ),
    )
    def _observe(
        self,
        capture_time_us: int = InputField(
            ge=0,
            description=(
                "The capture stamp, an integer number of microseconds on the robot's "
                "monotonic clock, the same stamp the capture's camera frames carry."
            ),
        ),
        state: dict[str, Any] = InputField(
            description=(
                "The robot state at the capture, as a JSON object whose keys the model defines."
            ),
        ),
    ) -> None:
        """Keep the state of one capture.

        A state whose stamp is stale for the synchronizer is dropped there and
        not kept for the session either, so it never joins a later capture.

        The contract checks both fields before the handler runs, so a malformed
        message never reaches it.
        """
        entry = StampedState(capture_time_us, state, time.monotonic())
        if self._stepped:
            # A stepped step joins its state from the buffer, not the synchronizer.
            self._observed.push(entry)
        elif self._push_state(entry) != "stale":
            self._observed.push(entry)
        self._pushed.set()

    def _put(self, queue: asyncio.Queue[Inbound], item: Inbound) -> None:
        """Queue *item* as a ``ReactorApp`` does, but run the commands that change no step now.

        An ``executed`` or a ``get_robot_status`` that is not a call of a step
        request skips the queue and the step lock, and so does such an
        ``observe`` in a session that is not stepped: their handlers only hand
        a report or a state over on the event loop, as a camera reader hands a
        frame, or read the status, so they need not wait for a ``generate()``
        that holds the lock, nor for the commands queued behind one. They run
        in the order they arrive.

        An ``end_episode``, a ``reset`` or a ``set_policy_enabled`` that turns
        a streamed session's policy off, from a sender whose role may send it,
        is queued and noted at once as a stop: until its handler has run, the step running
        sends no actions (:meth:`_deliver_actions`).
        """
        if isinstance(item, CommandEnvelope):
            name = type(item.command).name
            if item.step_request_id is None and (
                name in _UNLOCKED_COMMANDS or (name == "observe" and not self._stepped)
            ):
                task = asyncio.get_running_loop().create_task(self._run_now(item))
                self._observing.add(task)
                task.add_done_callback(self._observing.discard)
                return
            if self._stops_policy(item):
                self._stops[id(item)] = time.monotonic()
        super()._put(queue, item)

    def _stops_policy(self, envelope: CommandEnvelope) -> bool:
        """Return whether *envelope* asks the policy to stop, from a sender that may send it.

        That is an ``end_episode`` (for the running episode, when it names
        one), a ``reset`` or, in a streamed session, a ``set_policy_enabled``
        with ``enabled`` false, from no connection, the runtime's own, or one
        whose role may send it.
        A field the handler refuses for another reason ends the stop when the
        handler runs.
        """
        command = envelope.command
        name = type(command).name
        if name == "set_policy_enabled":
            # The policy switch leaves a stepped session's steps alone.
            if self._stepped or getattr(command, "enabled", None) is not False:
                return False
        elif name == "end_episode":
            wanted = getattr(command, "episode_id", None)
            running = self._episodes.current if self._episodes.running else None
            if wanted is not None and (running is None or episode_seed(wanted) != running.index):
                return False
        elif name != "reset":
            return False
        if envelope.conn_id is None:
            return True
        role = self._role_for(envelope.conn_id)
        if role is None:
            return False
        allowed = self.command_roles().get(name, frozenset(self.roles))
        reason = not_allowed_reason(
            role,
            name,
            allowed,
            in_step=envelope.step_request_id is not None,
            steps=self.roles[role].step,
        )
        return reason is None

    async def _dispatch_command(self, envelope: CommandEnvelope) -> None:
        """Run a command as a ``ReactorApp`` does, then end the stop it was noted as, if any."""
        try:
            await super()._dispatch_command(envelope)
        finally:
            self._stops.pop(id(envelope), None)

    async def _run_now(self, envelope: CommandEnvelope) -> None:
        """Run one command outside the queue and the step lock, timed as any command."""
        taken = time.monotonic()
        session = self._sessions_started
        try:
            await self._run_command(envelope)
        finally:
            self._report_command_timing(envelope, session, taken, taken, time.monotonic())

    @event(
        name="executed",
        description=(
            "Report how many rows of a step's actions chunk the robot played, from the first."
        ),
    )
    def _executed(
        self,
        step: Any = InputField(
            default=None,
            description="The step of the actions message whose chunk was played.",
        ),
        rows: Any = InputField(
            default=None,
            description="How many rows of the chunk were played, from the first.",
        ),
    ) -> None:
        """Take the robot's report on a chunk it played, or refuse a malformed one.

        Raises:
            CommandError: ``invalid_executed``, when ``step`` or ``rows`` is
                missing, not an integer, or negative. Nothing is kept.
        """
        try:
            played_step, played_rows = parse_executed(step, rows)
        except ExecutedError as refused:
            logger.debug("executed refused", reason=str(refused))
            raise CommandError(INVALID_EXECUTED, str(refused)) from None
        if not self._reports.report(played_step, played_rows):
            logger.debug("executed ignored: not the newest chunk sent", step=played_step)

    @event(name="join", description="Take a role in the session.")
    def _join(
        self,
        role: Any = InputField(default=None, description="The role to play, by name."),
        client: ClientInfo | None = None,
    ) -> Joined:
        """Give the sending connection *role* and answer it with ``joined``.

        The answer lists the commands the role may send, from
        :meth:`command_roles`, and gives the class's ``history`` and its
        period in microseconds, ``1 / fps`` rounded (``None`` on a class that
        declares no ``fps``), so a stepped robot knows how many frames to send
        with each request and how far apart.

        Raises:
            CommandError: ``unknown_role``, when the role is missing or not one
                of the class's ``roles``. The connection may join again.
        """
        refused = unknown_role_reason(role, self.roles)
        if refused is not None:
            logger.debug("join refused", reason=refused)
            raise CommandError(UNKNOWN_ROLE, refused)
        name: str = role
        if client is not None:
            self._roles[client.id] = name
            self._status_to = client.id
        commands = [command for command, roles in self.command_roles().items() if name in roles]
        return Joined(
            role=name,
            step=self.roles[name].step,
            commands=commands,
            history=self.history,
            period_us=self._period_us(),
        )

    @event(
        name="clock_offset",
        description=(
            "Report the runtime's clock minus the robot's, in microseconds, as the robot "
            "measured it, for the capture-to-action latency."
        ),
    )
    def _clock_offset(
        self,
        offset_us: int = InputField(
            description=(
                "The runtime's clock minus the robot's, an integer number of microseconds."
            ),
        ),
    ) -> None:
        """Keep the robot's clock offset for the session's latency figures.

        The contract refuses an ``offset_us`` that is missing or not an integer
        before the handler runs, and the offset held is kept.
        """
        self._clock_offset_us = offset_us
        self._status_if_changed()

    @event(
        name="set_policy_enabled",
        description=(
            "Turn the policy off, so the model is not called and no actions are sent, or on again."
        ),
    )
    def _set_policy_enabled(
        self,
        enabled: Any = InputField(
            default=None,
            description="Whether the policy runs: true or false.",
        ),
    ) -> None:
        """Turn the policy off or on, and tell every connection when that changes it.

        Raises:
            CommandError: ``invalid_policy_enabled``, when ``enabled`` is
                missing or not a boolean. The policy stays as it was.
        """
        if not isinstance(enabled, bool):
            raise CommandError(
                INVALID_POLICY_ENABLED,
                f"set_policy_enabled needs enabled, true or false; got {enabled!r}",
            )
        if enabled == self.policy_enabled:
            return
        logger.info("policy turned " + ("on" if enabled else "off"))
        if enabled:
            self._policy_on.set()
        else:
            self._policy_on.clear()
            self._reports.reset()
        self._status_if_changed()

    @property
    def policy_enabled(self) -> bool:
        """Whether the policy runs, as ``set_policy_enabled`` left it; on when a session starts."""
        return self._policy_on.is_set()

    @event(name="get_robot_status", description="Ask for the session's robot_status.")
    def _get_robot_status(self) -> RobotStatus:
        """Answer the sender with the session's ``robot_status``."""
        return self._status()

    @event(name="start_episode", description="Start an episode: the policy runs until it ends.")
    async def _start_episode(
        self,
        task: Any = InputField(
            default=None,
            description="The task the policy is asked to perform in the episode, if any.",
        ),
        seed: Any = InputField(
            default=None,
            description="An integer seed for the episode, if any.",
        ),
        metadata: Any = InputField(
            default=None,
            description="A JSON object kept with the episode, if any.",
        ),
    ) -> EpisodeStarted:
        """Start an episode from ``idle`` or ``ended``, with its task, seed and metadata.

        The episode keeps them on its :class:`Episode`, and its task is the
        ``task`` of every observation in it. The sender gets the episode it
        started as the command's reply, the same ``episode_started`` every
        connection gets, so it never takes the start of an episode another
        client began for its own.

        Raises:
            CommandError: ``invalid_episode``, when a field is malformed, and
                ``episode_running``, while an episode is running. Either
                changes nothing.
        """
        reason = parse_episode_start(task, seed, metadata)
        if reason is not None:
            raise CommandError(INVALID_EPISODE, f"start_episode: {reason}")
        if self._episodes.running:
            raise CommandError(
                EPISODE_RUNNING,
                "an episode is already running; end it with end_episode or reset first",
            )
        return await self._begin_episode(
            by="start_episode",
            cut=True,
            task=task,
            seed=None if seed is None else episode_seed(seed),
            metadata=metadata,
        )

    @event(name="end_episode", description="End the running episode: the policy stops.")
    async def _end_episode(
        self,
        result: Any = InputField(
            default=None,
            description="How the episode turned out: success, failure or aborted (the default).",
        ),
        detail: Any = InputField(
            default=None,
            description="Free text about the result, for a person to read, if any.",
        ),
        episode_id: Any = InputField(
            default=None,
            description=(
                "The episode to end, as episode_started numbered it; when given, "
                "end_episode ends that episode only, never another that started since."
            ),
        ),
    ) -> None:
        """End the running episode with its result; the session is ``ended`` until the next one.

        A ``result`` left out is ``aborted``; unless the result is
        ``success``, the episode's reason is ``end_episode``. With
        ``episode_id``, only that episode is ended: a client that saw episode
        3 run can end it without ending an episode 4 another client started
        meanwhile.

        The wait for the robot's ``executed`` report and the rows it reported
        end with the episode, so the next one starts owing none. The step
        running when the command arrives ends before it runs, and its actions
        are not sent.

        Raises:
            CommandError: ``invalid_episode``, when ``result`` is not one of
                :data:`~reactor_runtime.apps.robot.episodes.RESULTS`,
                ``detail`` is not a string or ``episode_id`` is not a whole
                number of at least 1, and ``no_episode``, while no episode is
                running or the one running is not ``episode_id``. Either
                changes nothing.
        """
        if result is not None and result not in RESULTS:
            raise CommandError(
                INVALID_EPISODE,
                f"end_episode: result must be one of {', '.join(RESULTS)}; got {result!r}",
            )
        if detail is not None and not isinstance(detail, str):
            raise CommandError(
                INVALID_EPISODE, f"end_episode: detail must be a string; got {detail!r}"
            )
        wanted = None if episode_id is None else episode_seed(episode_id)
        if episode_id is not None and (wanted is None or wanted < 1):
            raise CommandError(
                INVALID_EPISODE,
                f"end_episode: episode_id must be a whole number of at least 1; got {episode_id!r}",
            )
        if not self._episodes.running:
            raise CommandError(
                NO_EPISODE, f"no episode is running; the session is {self._episodes.phase}"
            )
        running = self._episodes.current
        if wanted is not None and running is not None and running.index != wanted:
            raise CommandError(
                NO_EPISODE,
                f"episode {wanted} is not running; episode {running.index} is",
            )
        await self._finish_episode("end_episode", result=result or "aborted", detail=detail)

    @event(
        name="reset",
        description="End the running episode, if any, and go back to idle.",
    )
    async def _reset(self) -> None:
        """End the running episode, if any, and leave the session ``idle``; never refused.

        An episode it ends drops the ``executed`` wait and rows, and the
        actions of the step running when it arrives, as ``end_episode`` does.
        """
        if self._episodes.running:
            await self._finish_episode("reset")
        self._episodes.reset()
        self._status_if_changed()

    def episode_phase(self) -> EpisodePhase:
        """Return where the session stands in its episode life cycle.

        Returns:
            ``"idle"`` before its first episode and after ``reset``,
            ``"running"`` while an episode runs and the policy steps,
            ``"ended"`` once it ended, until the next one starts.
        """
        return self._episodes.phase

    def _step_episode(self) -> Episode | None:
        """Return the episode the next policy step runs in, or ``None`` if it runs in none.

        That is the running episode or, in ``"implicit"`` mode with none
        running, the one the step starts.
        """
        if self._episodes.running:
            return self._episodes.current
        if self.episodes == "implicit":
            return Episode(self._episodes.started + 1)
        return None

    def robot_status(self) -> RobotStatus:
        """Return the session's ``robot_status`` as it stands now.

        Returns:
            A :class:`~reactor_runtime.apps.robot.status.RobotStatus` whose
            counts run from the start of the session.
        """
        return self._status()

    def role_of(self, client: ClientInfo) -> str | None:
        """Return the role *client* plays.

        Args:
            client: The connection, as a handler's reserved ``client``
                parameter or a lifecycle hook receives it.

        Returns:
            The name in :attr:`roles` it joined as, ``default_role`` for the
            runtime's own connection, or ``None`` for a connection that has
            not joined yet.
        """
        return self._role_for(client.id)

    def _robot_connected(self) -> bool:
        """Return whether a connection that joined as a role that steps is still connected."""
        return any(
            self.roles[role].step
            for conn_id, role in self._roles.items()
            if conn_id in self._clients
        )

    def _role_for(self, conn_id: ConnId) -> str | None:
        """Return the role the connection *conn_id* plays, ``None`` before it joined."""
        role = self._roles.get(conn_id)
        if role is not None:
            return role
        client = self._clients.get(conn_id)
        return self.default_role if client is not None and client.system else None

    async def _run_command(self, envelope: CommandEnvelope) -> None:
        """Refuse a command out of the join order or the sender's role, else run it.

        A connection's first command is ``join``, sent once: any other command
        before it is answered with ``not_joined``, a second ``join`` with
        ``already_joined``. A command the sender's role may not send is
        answered with ``command_not_allowed`` and a reason naming the role and
        the command. A refused command's handler is not called. The runtime's
        own connection never joins and plays ``default_role``; a command with
        no connection, such as one of the session's starting input, is not
        checked.
        """
        conn_id = envelope.conn_id
        if conn_id is not None:
            name = type(envelope.command).name
            client = self._clients.get(conn_id)
            if not (client is not None and client.system):
                joined = conn_id in self._roles
                if name == "join" and joined:
                    logger.debug("join refused: the connection already joined")
                    self._fail(
                        envelope,
                        CommandFailure(
                            ALREADY_JOINED,
                            f"the connection already joined as {self._roles[conn_id]!r}",
                        ),
                    )
                    return
                if name != "join" and not joined:
                    logger.debug("command refused: the connection has not joined", command=name)
                    self._fail(
                        envelope,
                        CommandFailure(NOT_JOINED, f"{name} needs a join first"),
                    )
                    return
            role = self._role_for(conn_id)
            if role is not None:
                reason = not_allowed_reason(
                    role,
                    name,
                    self.command_roles().get(name, frozenset(self.roles)),
                    in_step=envelope.step_request_id is not None,
                    steps=self.roles[role].step,
                )
                if reason is not None:
                    logger.debug("command not allowed", command=name, role=role)
                    self._fail(envelope, CommandFailure(COMMAND_NOT_ALLOWED, reason))
                    return
        self._status_to = None
        await super()._run_command(envelope)
        joined, self._status_to = self._status_to, None
        if joined is not None:
            # A join always changes the connections per role, so every
            # connection gets the status, the joiner right after its joined.
            self._status_if_changed()

    async def _dispatch_step(self, request: StepEnvelope) -> None:
        """Refuse a step request from a role that does not step, else take it as a ``ReactorApp``.

        A connection that has not joined does not step. A request one of whose
        calls was already refused is answered with that call's failure, as on
        a ``ReactorApp``. One that would run while no episode is running is
        refused with :data:`~reactor_runtime.apps.robot.episodes.NOT_IN_EPISODE`
        in ``"explicit"`` mode, and starts an episode in ``"implicit"`` mode.
        """
        role = self._role_for(request.conn_id)
        failed = (request.conn_id, request.request_id) in self._failed_step_calls
        if (role is None or not self.roles[role].step) and not failed:
            logger.debug("step request not allowed", role=role)
            self._refuse_step(
                request,
                self._sessions_started,
                "the connection has not joined, so it may not request a step"
                if role is None
                else f"role {role!r} does not step, so it may not request a step",
            )
            return
        if not failed and self._step_closed() is None and not self._episodes.running:
            if self.episodes == "explicit":
                logger.debug("step request refused: no episode is running")
                self._refuse_step(request, self._sessions_started, NOT_IN_EPISODE)
                return
            async with self._step_lock:
                if not self._episodes.running:
                    # The request's own state is already held; the previous
                    # episode's end dropped what came before it.
                    await self._begin_episode(by="implicit", cut=False)
        await super()._dispatch_step(request)

    async def _dispatch_push(self, push: PushEnvelope) -> None:
        """Drop frames pushed by a role that does not step, else write them as a ``ReactorApp``.

        A connection that has not joined does not step.
        """
        role = self._role_for(push.conn_id)
        if role is None or not self.roles[role].step:
            logger.debug("pushed frames dropped: the role does not step", role=role)
            return
        await super()._dispatch_push(push)

    async def _dispatch_reactor_event(self, event: ReactorEvent) -> None:
        """Run the lifecycle as a ``ReactorApp`` does, then drop the inputs and roles it ends.

        The inputs go when the last client leaves, and also when the last
        connection whose role steps leaves while others stay: the robot that
        connects next may bring a new clock, whose stamps would be stale
        against the old one's.

        The robot leaving ends the running episode: the last connection whose
        role steps, or the last connection of any role. A session starts and
        ends with no episode.

        The policy is switched on before the ``@session_started`` and
        ``@session_ended`` hooks run, so they see ``policy_enabled`` true.
        """
        if isinstance(event, SessionStarted):
            self._policy_on.set()
        await super()._dispatch_reactor_event(event)
        robot_left = False
        if isinstance(event, ClientDisconnected):
            left = self._roles.pop(event.conn_id, None)
            robot_left = left is not None and self.roles[left].step and not self._robot_connected()
            if event.total == 0 or robot_left:
                # Whether an episode runs is read under the step lock: a step
                # waiting in process_input() may yet start one, and it must end.
                async with self._step_lock:
                    if self._episodes.running:
                        await self._finish_episode("robot_left")
                    # The robot that connects next may bring a new clock, and
                    # never saw the old chunk, so it owes no report.
                    self._observed.clear()
                    self._reset_inputs()
                    self._refusing.clear()
                    self._reports.reset()
                    self._requested_last_us = None
                    if robot_left:
                        # Its clock has an offset of its own.
                        self._latency.clear()
                        self._clock_offset_us = None
        elif isinstance(event, SessionEnded):
            self._roles.clear()
        if isinstance(event, SessionStarted | SessionEnded):
            async with self._step_lock:
                self._episodes.clear()
                self._observed.reset()
                self._reset_inputs()
                self._refusing.clear()
                self._unstamped = 0
                self._actions_failed = 0
                self._executed_timeouts = 0
                self._latency.clear()
                self._clock_offset_us = None
                self._requested_last_us = None
                self._status_base = self._sync.stats()
                self._status_key = None
                self._step_views.reset()
                self._reports.reset()
                if isinstance(event, SessionStarted):
                    self._policy_steps = 0
        if isinstance(event, ClientDisconnected):
            self._status_if_changed()

    async def _before_session_ended(self) -> None:
        """End the running episode and switch the policy on, before ``@session_ended`` runs.

        The live gate has already dropped and the step lock is held, so no
        step starts an episode, or sends actions, after the last one ends.
        """
        if self._episodes.running:
            await self._finish_episode("session_ended")
        self._policy_on.set()

    async def _begin_episode(
        self,
        *,
        by: str,
        cut: bool,
        task: str | None = None,
        seed: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> EpisodeStarted:
        """Start an episode, run the ``episode_started`` hook and tell every client.

        Returns the ``episode_started`` sent. The caller holds the step lock.

        With *cut*, the inputs held so far are dropped first. A streamed step
        that starts an episode on its own passes ``False``: its observation is
        the episode's first, and what it was built from arrived after the
        previous episode ended, whose end dropped the rest.
        """
        if cut:
            self._cut_inputs()
        self._episodes.start(task=task, seed=seed, metadata=metadata)
        episode = self._episodes.current
        assert episode is not None
        logger.info("episode started", episode=episode.index, by=by, task=task, seed=seed)
        await self._call_hook(
            self.__robot_episode_hooks__.get("episode_started"), None, episode=episode
        )
        started = EpisodeStarted(
            episode_id=episode.index,
            task=episode.task,
            seed=episode.seed,
            metadata=thaw_json(episode.metadata),
        )
        await self.send(started)
        self._status_if_changed()
        return started

    async def _finish_episode(
        self,
        by: EpisodeEndReason,
        *,
        result: EpisodeResult = "aborted",
        detail: str | None = None,
    ) -> None:
        """End the running episode, drop its inputs, run ``episode_ended`` and tell every client.

        The episode ends with *result*, ``aborted`` unless ``end_episode``
        declared another, and *detail*; *by* what is its reason unless the
        result is ``success``. The caller holds the
        step lock and has checked that an episode runs. The ``executed`` wait
        and rows of the episode are dropped with it.
        """
        self._episodes.end(by, result=result, detail=detail)
        self._reports.reset()
        self._cut_inputs()
        index = self._episodes.started
        logger.info("episode ended", episode=index, by=by, result=result)
        await self._call_hook(
            self.__robot_episode_hooks__.get("episode_ended"),
            None,
            episode=self._episodes.current,
        )
        await self.send(
            EpisodeEnded(
                episode_id=index,
                result=result,
                reason=self._episodes.reason,
                detail=detail,
                steps=self._episodes.steps,
                duration_ms=self._episodes.duration_ms,
            )
        )
        self._status_if_changed()

    def _cut_inputs(self) -> None:
        """Drop what the synchronizer, the history window and the ``observe`` buffer hold.

        Unlike :meth:`_reset_inputs`, the synchronizer keeps the stamps it
        saw, so a frame or state captured before the cut and arriving after it
        is stale and never reaches the next episode. In a stepped session the
        camera frames pushed and not yet used are dropped too.
        """
        self._sync.cut()
        if self._history is not None:
            self._history.reset()
        self._observed.clear()
        if self._stepped:
            for name in self._cameras:
                self._input_buffers[name].clear()

    async def _run_streamed(self) -> None:
        """Feed the synchronizer from a reader per camera and run the policy loop.

        Starts from the states the session already holds, no frame and no
        ``executed`` report awaited, and drops everything the synchronizer
        holds once the gate drops. A view frame still queued when the gate
        drops is not emitted, and every view frame is stamped with the session
        the loop serves. With ``trigger = "executed"``, a step that sent a
        chunk holds the next one until the robot reports it, or until
        ``executed_timeout_ms`` has passed.

        Raises:
            Exception: Whatever :meth:`process_output` raised, which by default
                is the error :meth:`generate` raised, or a camera reader's
                failure. It ends the model loop, as on a ``ReactorApp``.
        """
        drops = self._gate_drops
        self._gate_dropped.clear()

        def is_open() -> bool:
            return self._live.is_set() and self._gate_drops == drops

        self._sync.reset()
        self._history = self._new_history()
        self._refusing.clear()
        self._reports.reset()
        for entry in self._observed.entries():
            self._push_state(entry)
        served = self._sessions_started

        async def emit_views(outputs: Sequence[Output], interval_s: float | None) -> bool:
            # Frames queued before the gate dropped are not shown, and a tick
            # in flight counts toward the session it was read in, not the next.
            if not is_open():
                return False
            token = STEP_SESSION.set(served)
            try:
                await self._emit_views(outputs, interval_s)
            finally:
                STEP_SESSION.reset(token)
            return True

        views = ViewEmitter(self.view_outputs(), emit_views)
        self._views = views
        views.start()

        def read(camera: str, frame: InputFrame, source: ConnId | None) -> None:
            views.offer(camera, frame)
            self._take_frame(camera, frame, source)

        readers = [
            asyncio.create_task(read_camera(name, self._input_buffers[name], read, is_open))
            for name in self._cameras
        ]
        heartbeat = asyncio.create_task(self._send_status_every(STATUS_INTERVAL_S))
        pacer = PolicyPacer(float(self.fps) if self._fps_pinned else None)
        try:
            while is_open():
                _raise_failed(readers)
                if self._reports.awaiting is not None:
                    self._expire_executed_wait()
                    remaining = self._reports.remaining()
                    poll = READ_POLL_S if remaining is None else min(READ_POLL_S, remaining)
                    # Bounded, so the loop sees the gate drop and the timeout while it waits.
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(poll):
                            await self._reports.wait()
                    self._expire_executed_wait()
                    continue
                if not self._policy_on.is_set():
                    # Bounded, so the loop sees the gate drop while it waits.
                    with contextlib.suppress(TimeoutError):
                        async with asyncio.timeout(READ_POLL_S):
                            await self._policy_on.wait()
                    continue
                await pacer.wait(self._gate_dropped)
                if not is_open():
                    break
                if not self._policy_on.is_set():
                    continue
                # Cleared before the step, so a push while it runs wakes the next wait.
                self._pushed.clear()
                if not await self._policy_step(pacer):
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._pushed.wait(), timeout=_REFUSED_SLEEP)
                else:
                    await asyncio.sleep(0)
        finally:
            heartbeat.cancel()
            for reader in readers:
                reader.cancel()
            await asyncio.wait([heartbeat, *readers])
            await views.stop()
            self._reset_inputs()
        _raise_failed(readers)

    async def _emit_views(self, outputs: Sequence[Output], interval_s: float | None) -> None:
        """Emit one frame of several views as one chunk, dropped downstream if it cannot wait."""
        await self.output._emit_together(outputs, compute_time=interval_s, drop=True)

    def _expire_executed_wait(self) -> None:
        """End the wait for an ``executed`` report once ``executed_timeout_ms`` has passed."""
        step = self._reports.expire()
        if step is None:
            return
        self._executed_timeouts += 1
        logger.warning(
            "executed report timed out: the loop goes on without it",
            step=step,
            timeout_ms=self.executed_timeout_ms,
        )

    async def _policy_step(self, pacer: PolicyPacer) -> bool:
        """Run one step of the policy loop; return whether it ran or was refused."""
        async with self._step_lock:
            if not self._policy_on.is_set():
                # Turned off while this step waited for the lock.
                return True
            session = self._sessions_started
            input_started = time.perf_counter()
            self._capture = None
            self._observation = None
            try:
                try:
                    if not self._episodes.running and self.episodes == "explicit":
                        raise ApplicationError(NOT_IN_EPISODE)
                    observation = await self.process_input()
                except ApplicationError as refused:
                    self._report_input_waits(session, report=False)
                    reason = f"{type(refused).__name__}: {refused}"
                    if reason != self._last_refusal:
                        logger.debug(
                            "step refused", reason=str(refused), kind=type(refused).__name__
                        )
                        self._last_refusal = reason
                    return False
                pacer.started()
                self._last_refusal = None
                if not self._episodes.running:
                    await self._begin_episode(by="implicit", cut=False)
                if isinstance(observation, Observation) and self._capture is None:
                    self._capture = _StepCapture(
                        observation.step, observation.capture_time_us, time.monotonic()
                    )
                episode_step = self._episodes.count_step()
                if self._capture is not None:
                    self._capture = replace(
                        self._capture, episode=self._episodes.started, episode_step=episode_step
                    )
                self._policy_steps += 1
                input_ms = (time.perf_counter() - input_started) * 1000.0
                self._report_input_waits(session)
                outcome: StepOutcome = await _run_to_end(self._generate, observation)
                output_started = time.perf_counter()
                returned = await self.process_output(outcome)
                stages = self._step_stages(
                    input_ms, outcome.elapsed, (time.perf_counter() - output_started) * 1000.0
                )
                undelivered, message = await self._deliver_actions(outcome)
                if (
                    self.max_episode_steps is not None
                    and self._episodes.running
                    and self._episodes.steps >= self.max_episode_steps
                ):
                    await self._finish_episode("max_episode_steps")
                saved = (
                    None
                    if undelivered is not None or not self._step_results.enabled
                    else self._saved_step(outcome, observation, message)
                )
            finally:
                self._capture = None
                self._observation = None

        report = _step_report(returned, outcome)
        if undelivered is not None:
            report = replace(report, error=undelivered)
        if self._step_results.enabled and report.error is None:
            # The class's file names are its own, whether or not it built each one.
            returned = {
                name: data for name, data in report.files.items() if name not in ROBOT_FILES
            }
            generated = {} if saved is None else await self._step_files(saved)
            report = replace(report, files={**returned, **generated})
        rate = None
        if report.output is not None:
            pace = None if self._fps_pinned else outcome.elapsed
            token = STEP_SESSION.set(session)
            try:
                await self.emit(report.output, compute_time=pace)
            finally:
                STEP_SESSION.reset(token)
            rate = self._playout_rate(self._to_bundle(report.output).frame_count, pace)
        report, files = await self._take_returned_files(report)
        self._report_step(report, session, rate, stages, files=files)
        return True

    async def _deliver_actions(
        self, outcome: StepOutcome
    ) -> tuple[str | None, ActionsMessage | None]:
        """Send the step's actions to every connection, the requester of a stepped step aside.

        Sends nothing for a step whose ``generate()`` did not return
        :class:`Actions`, whose capture is unknown, or whose episode is no
        longer running, as when ``process_output()`` ended it. Nor for a step
        that ran while an ``end_episode``, a ``reset`` or a
        ``set_policy_enabled`` turning the policy off waited for it: those
        actions are dropped and logged. Only a
        streamed step's actions are awaited as the newest chunk sent, for
        the ``executed`` report.

        Returns:
            Why the actions could not be sent, when the step failed for it,
            and the message sent, if one was.
        """
        actions = outcome.result
        capture = self._capture
        if outcome.error is not None or not isinstance(actions, Actions) or capture is None:
            if isinstance(actions, Actions) and capture is None:
                logger.warning("actions not sent: the step's input is not an Observation")
            return None, None
        if not self._episodes.running or self._episodes.started != capture.episode:
            logger.info(
                "actions not sent: their episode ended",
                step=capture.step,
                episode=capture.episode,
            )
            return None, None
        if self._stops:
            logger.info(
                "actions not sent: a stop arrived while their step ran",
                step=capture.step,
                episode=capture.episode,
                stop_waited_ms=(time.monotonic() - min(self._stops.values())) * 1000.0,
            )
            return None, None
        extra = dict(actions.extra)
        try:
            json.dumps(extra, allow_nan=False)
        except (TypeError, ValueError) as error:
            logger.warning(
                "actions not sent: Actions.extra is not JSON",
                step=capture.step,
                code=INVALID_ACTIONS,
                error=str(error),
            )
            reason = "The policy's actions carry an extra that is not JSON."
            self._actions_failed += 1
            await self._send_step_message(
                ActionsFailed(
                    step=capture.step,
                    capture_time_us=capture.capture_time_us,
                    code=INVALID_ACTIONS,
                    reason=reason,
                )
            )
            return reason, None
        sent_us = runtime_now_us()
        self._latency.add(capture.capture_time_us, sent_us)
        message = type(self).__robot_actions_message__(
            step=capture.step,
            capture_time_us=capture.capture_time_us,
            episode_id=capture.episode,
            episode_step=capture.episode_step,
            chunk=actions.chunk.tolist(),
            dt_ms=actions.dt_ms,
            names=None if actions.names is None else list(actions.names),
            extra=extra,
            generate_ms=outcome.elapsed * 1000.0,
            observation_age_ms=(time.monotonic() - capture.received_at) * 1000.0,
            capture_to_action_ms=self._latency.latency_ms(
                capture.capture_time_us, sent_us, self._clock_offset_us
            ),
        )
        await self._send_step_message(message)
        if self._requester is None:
            self._reports.sent(capture.step, wait=self.trigger == "executed")
        return None, message

    def _saved_step(
        self, outcome: StepOutcome, observation: Any, message: ActionsMessage | None
    ) -> _SavedStep | None:
        """Return what the running step keeps in its step result, or ``None`` without a capture.

        Called under the step lock once the step's actions went out and its
        episode ended, if the step ended it. The observation kept is the one
        the default ``process_input()`` built from the capture, whatever an
        override returned to ``generate()``; *observation*, the step's input,
        only when that default did not run and the input is an
        :class:`Observation`. A file whose record JSON cannot hold, such as
        one with a NaN or an infinite number, is left out and logged; the
        step and the loop go on.
        """
        capture = self._capture
        if capture is None:
            return None
        observed = self._observation
        if observed is None and isinstance(observation, Observation):
            observed = observation
        actions = outcome.result if isinstance(outcome.result, Actions) else None
        record = step_record(
            step=capture.step,
            capture_time_us=capture.capture_time_us,
            episode_id=capture.episode,
            episode_step=capture.episode_step,
            actions=actions,
            sent=message is not None,
            generate_ms=outcome.elapsed * 1000.0,
            observation_age_ms=(
                message.observation_age_ms
                if message is not None
                else (time.monotonic() - capture.received_at) * 1000.0
            ),
            capture_to_action_ms=None if message is None else message.capture_to_action_ms,
            observation=observed,
        )
        files: dict[str, bytes] = {}
        _encode_into(files, STEP_FILE, record, capture.step)
        episode = self._episodes.current
        if episode is not None and episode.index == capture.episode:
            _encode_into(
                files,
                EPISODE_FILE,
                episode_record(
                    episode_id=capture.episode,
                    task=episode.task,
                    seed=episode.seed,
                    metadata=thaw_json(episode.metadata),
                    steps=self._episodes.steps,
                    duration_ms=self._episodes.duration_ms,
                    result=episode.result,
                    reason=episode.reason,
                    detail=episode.detail,
                ),
                capture.step,
            )
        if not self.save_observations or observed is None:
            return _SavedStep(files)
        _encode_into(files, STATE_FILE, dict(observed.state), capture.step)
        frames = {name: observed.frames[name] for name in self._cameras if name in observed.frames}
        return _SavedStep(files, frames)

    async def _step_files(self, saved: _SavedStep) -> dict[str, bytes]:
        """Return the files of *saved*, with its camera frames encoded on a worker thread."""
        files = dict(saved.files)
        if saved.frames:
            inputs = await asyncio.to_thread(
                encode_inputs, saved.frames, float(self.fps), self._step_results
            )
            if inputs is not None:
                files[INPUTS_FILE] = inputs
        return files

    async def _send_status_every(self, interval_s: float) -> None:
        """Send ``robot_status`` to every connection each *interval_s* seconds, until cancelled."""
        while True:
            await asyncio.sleep(interval_s)
            self._broadcast_status()

    def _status(self) -> RobotStatus:
        """Return the session's ``robot_status`` as it stands now."""
        stats = self._sync.stats()
        p50, p95 = self._latency.percentiles(self._clock_offset_us)
        return RobotStatus(
            runtime_time_us=runtime_now_us(),
            steps=self._policy_steps,
            connections=self._connections(),
            refusing=sorted(self._refusing),
            sync=sync_counts(stats, self._status_base),
            buffered=dict(stats.buffered),
            observe=observe_counts(self._observed.stats()),
            unstamped=self._unstamped,
            actions_failed=self._actions_failed,
            executed_timeouts=self._executed_timeouts,
            clock_offset_us=self._clock_offset_us,
            capture_to_action_p50_ms=p50,
            capture_to_action_p95_ms=p95,
            policy_enabled=self.policy_enabled,
            episode_phase=self._episodes.phase,
            episode_id=self._episodes.started if self._episodes.running else None,
        )

    def _connections(self) -> dict[str, int]:
        """Return how many connections joined as each role; the runtime's own never joins."""
        counts = dict.fromkeys(self.roles, 0)
        for conn_id in self._clients:
            role = self._roles.get(conn_id)
            if role is not None:
                counts[role] += 1
        return counts

    def _status_if_changed(self) -> bool:
        """Send ``robot_status`` to every connection if the session's state changed; say if sent.

        The state is what a client acts on rather than reads as a trend: the
        connections per role, the cameras refused, whether the robot's clock
        offset is known, whether the policy is on and the episode phase and
        id. Counts that move with every step go out once a second instead. A
        connection arriving sends nothing: it has not settled the wire format
        its messages take yet, so the status reaches it with its ``join`` or
        the next beat.
        """
        status = self._status()
        if _status_key(status) == self._status_key:
            return False
        self._broadcast_status(status)
        return True

    def _broadcast_status(self, status: RobotStatus | None = None) -> None:
        """Send *status*, or the current one, to every connection; remember the state it shows."""
        if status is None:
            status = self._status()
        self._status_key = _status_key(status)
        if self._out_broadcast is not None:
            self._out_broadcast(status)

    def _push_state(self, entry: StampedState) -> Pushed:
        """Hand one stamped robot state to the synchronizer and return what became of it."""
        pushed = self._sync.push(
            STATE_TRACK,
            entry.capture_time_us,
            _Received(entry.state, entry.received_at),
            arrived_at=entry.received_at,
        )
        self._on_pushed(STATE_TRACK, pushed)
        self._remember(STATE_TRACK, entry.capture_time_us, entry.state, pushed)
        return pushed

    def _take_frame(self, camera: str, frame: InputFrame, source: ConnId | None) -> None:
        """Hand one camera frame to the synchronizer, or refuse it when it has no stamp.

        A frame sent by a connection that has not joined, or whose role does
        not step, is dropped.
        """
        if source is not None:
            role = self._role_for(source)
            if role is None or not self.roles[role].step:
                return
        now = time.monotonic()
        stamp = frame.capture_time_us
        if stamp is None:
            if self.require_stamps:
                self._refuse_unstamped(camera)
                return
            stamp = round(now * 1_000_000)
        elif camera in self._refusing:
            self._refusing.discard(camera)
            self._status_if_changed()
        pushed = self._sync.push(camera, stamp, _Received(frame, now), arrived_at=now)
        self._on_pushed(camera, pushed)
        self._remember(camera, stamp, frame.data, pushed)
        self._pushed.set()

    def _refuse_unstamped(self, camera: str) -> None:
        """Count an unstamped frame and tell every connection the first time in a row."""
        self._unstamped += 1
        if camera in self._refusing:
            return
        self._refusing.add(camera)
        reason = (
            f"frames on camera {camera!r} carry no capture_time_us; this policy requires "
            "every frame to be stamped with its capture time, so they are dropped"
        )
        logger.warning("unstamped frames refused", camera=camera)
        if self._out_broadcast is not None:
            self._out_broadcast(FramesRefused(track=camera, reason=reason))
        self._status_if_changed()

    def _on_pushed(self, track: str, pushed: Pushed) -> None:
        """Log what the synchronizer did with an item."""
        if pushed == "stale":
            logger.debug("stale stamp dropped", track=track)

    def _period_us(self) -> int | None:
        """Return ``1 / fps`` in whole microseconds, at least 1, or ``None`` with no ``fps``."""
        if not _fps_is_author_pinned(type(self)):
            return None
        return max(1, round(1_000_000 / float(self.fps)))

    def _new_history(self) -> HistoryWindow | None:
        """Return an empty history window for the class's settings, or ``None`` without one."""
        period_us = self._period_us()
        if self.history == 1 or period_us is None:
            return None
        deadline_ms = self.sync_deadline_ms or 0
        return HistoryWindow(
            (*self._cameras, STATE_TRACK),
            length=self.history,
            period_us=period_us,
            fill=self.history_fill,
            lag_us=period_us + _tolerance_us(self.sync_tolerance_ms) + _tolerance_us(deadline_ms),
        )

    def _remember(self, track: str, capture_time_us: int, item: Any, pushed: Pushed) -> None:
        """Keep an item the synchronizer took in the history window."""
        if self._history is None or pushed == "stale":
            return
        self._history.push(track, capture_time_us, item)

    def _reset_inputs(self) -> None:
        """Drop everything the synchronizer and the history window hold."""
        self._sync.reset()
        if self._history is not None:
            self._history.reset()


ReactorRobotApp.__robot_command_roles__ = _command_roles(ReactorRobotApp, ReactorRobotApp.roles)
ReactorRobotApp.__robot_episode_hooks__ = episode_hooks(ReactorRobotApp)


@dataclass(frozen=True, slots=True)
class _Received:
    """One frame or state in the synchronizer, with when the runtime took it (monotonic seconds)."""

    item: Any
    at: float


@dataclass(frozen=True, slots=True)
class _StepCapture:
    """The capture the running step observed: its step, its stamp and when it first arrived.

    ``episode`` and ``episode_step`` are the episode the step runs in and the
    step's number in it, set once the step is in its episode.
    """

    step: int
    capture_time_us: int
    received_at: float
    episode: int = 0
    episode_step: int = 0


@dataclass(frozen=True, slots=True)
class _SavedStep:
    """What one step keeps in its step result: its JSON files, and the frames to encode."""

    files: dict[str, bytes]
    frames: Mapping[str, np.ndarray] | None = None


_INVALID_ACTIONS_MESSAGE = (
    "The policy returned actions that are malformed or do not match the class's declarations."
)

_UNLOCKED_COMMANDS = frozenset({"executed", GET_ROBOT_STATUS})
"""The built-in commands that change no step and run as they arrive, outside the step lock."""


def _status_key(status: RobotStatus) -> tuple[Any, ...]:
    """Return the part of *status* whose change is sent at once: the session's state, no count."""
    return (
        tuple(status.connections.items()),
        tuple(status.refusing),
        status.clock_offset_us is not None,
        status.policy_enabled,
        status.episode_phase,
        status.episode_id,
    )


def _resolve_chunk(cls: type) -> type[ActionChunk] | None:
    """Return the :class:`ActionChunk` subclass the class's ``actions`` annotation names.

    Raises:
        TypeError: The class annotates ``actions`` with something other than
            an :class:`ActionChunk` subclass, or with one that declares no
            field or no ``period_ms``.
    """
    try:
        hint = get_type_hints(cls).get("actions")
    except Exception:
        raw = cls.__dict__.get("__annotations__", {}).get("actions")
        hint = raw if isinstance(raw, type) else None
    if hint is None:
        return None
    if not (isinstance(hint, type) and issubclass(hint, ActionChunk)):
        raise TypeError(
            f"{cls.__qualname__}.actions must be annotated with an ActionChunk subclass, "
            f"got {hint!r}"
        )
    if not hint.groups() or hint.period_ms is None:
        raise TypeError(
            f"{cls.__qualname__}.actions: {hint.__qualname__} needs at least one field and a "
            "period_ms"
        )
    return hint


def _resolve_proprio(cls: type) -> type[Proprio] | None:
    """Return the :class:`Proprio` subclass the class's ``proprio`` annotation names.

    Raises:
        TypeError: The class annotates ``proprio`` with something other than a
            :class:`Proprio` subclass.
    """
    try:
        hint = get_type_hints(cls).get("proprio")
    except Exception:
        raw = cls.__dict__.get("__annotations__", {}).get("proprio")
        hint = raw if isinstance(raw, type) else None
    if hint is None:
        return None
    if not (isinstance(hint, type) and issubclass(hint, Proprio)):
        raise TypeError(
            f"{cls.__qualname__}.proprio must be annotated with a Proprio subclass, got {hint!r}"
        )
    return hint


@dataclass(frozen=True)
class _CaptureFieldInfo(FieldInfo):
    """The ``capture_time_us`` field of ``observe``, which names the policy's embodiment."""

    embodiment: str | None = None

    def schema_extras(self) -> dict[str, Any]:
        """Return the embodiment's name as ``x-reactor-embodiment``, when the class has one."""
        return {} if self.embodiment is None else {"x-reactor-embodiment": self.embodiment}


def _stamp_observe(cls: type[ReactorRobotApp]) -> None:
    """Give *cls* an ``observe`` command that takes the fields of its ``proprio`` type.

    Each field of the type becomes a parameter of ``observe``, next to
    ``capture_time_us``, in place of the untyped ``state`` object. A class with
    neither a ``proprio`` type nor an ``embodiment`` keeps the command it
    inherits. The generated handler hands the state to the built-in one as a
    plain mapping, so the synchronizer, the history window and the step results
    see the same state either way. ``capture_time_us`` names the embodiment in
    the schema as ``x-reactor-embodiment``, since every ``observe`` carries it.
    """
    proprio = cls.__robot_proprio__
    embodiment = cls.embodiment if isinstance(cls.embodiment, Embodiment) else None
    if proprio is None and embodiment is None:
        return
    builtin = ReactorRobotApp.__dict__["_observe"]
    base: EventHandler = getattr(builtin, EVENT_ATTR)
    fields = base.command.__command_fields__
    stamp = fields["capture_time_us"].info
    capture_info = _CaptureFieldInfo(
        **{field.name: getattr(stamp, field.name) for field in dataclasses.fields(stamp)},
        embodiment=None if embodiment is None else embodiment.name,
    )
    parameters: list[tuple[str, Any] | tuple[str, Any, Any]] = [
        ("capture_time_us", int, capture_info)
    ]
    if proprio is None:
        parameters.append(("state", dict[str, Any], fields["state"].info))

        def _observe(self: ReactorRobotApp, capture_time_us: int, state: dict[str, Any]) -> None:
            builtin(self, capture_time_us, state)

    else:
        parameters.extend(
            (name, annotation, info)
            for name, (annotation, info) in proprio.__proprio_fields__.items()
        )

        def _observe(self: ReactorRobotApp, capture_time_us: int, **state: Any) -> None:
            builtin(self, capture_time_us, state)

    _observe.__qualname__ = f"{cls.__qualname__}._observe"
    _observe.__doc__ = builtin.__doc__
    setattr(
        _observe,
        EVENT_ATTR,
        EventHandler(
            name="observe",
            description=base.description,
            command=make_command("observe", parameters),
            is_async=False,
            reserved=base.reserved,
        ),
    )
    setattr(_observe, _BUILTIN_ATTR, "observe")
    cls._observe = _observe


def _camera_names(cls: type[ReactorApp]) -> tuple[str, ...]:
    """Return the video inputs *cls* declares, in declaration order."""
    holder = cls._find_holder(MediaInput)
    if holder is None:
        return ()
    _, inputs = holder
    return tuple(name for name, info in inputs.__tracks__.items() if info.kind is TrackKind.VIDEO)


async def _run_to_end[**P, R](func: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    """Run *func* on a worker thread and return its result, never leaving it running.

    A cancellation that lands while *func* runs is held until *func* returns,
    then raised: a worker thread cannot be stopped, so the caller waits for
    it rather than leave it running behind a cancelled task.
    """
    work = asyncio.ensure_future(asyncio.to_thread(func, *args, **kwargs))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        while not work.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({work})
        raise


def _input_names(cls: type[ReactorApp]) -> tuple[str, ...]:
    """Return every input track *cls* declares, video or audio."""
    holder = cls._find_holder(MediaInput)
    if holder is None:
        return ()
    _, inputs = holder
    return tuple(inputs.__tracks__)


def _check_sync(owner: str, cameras: tuple[str, ...], reference: Any, tolerance_ms: Any) -> None:
    """Check a class's ``sync_reference`` and ``sync_tolerance_ms`` settings.

    Raises:
        TypeError: ``sync_reference`` is neither ``None``, one of *cameras*,
            nor :data:`STATE_TRACK`, or ``sync_tolerance_ms`` is not a finite
            number of at least 0.
    """
    tracks = (*cameras, STATE_TRACK)
    if reference is not None and (not isinstance(reference, str) or reference not in tracks):
        raise TypeError(
            f"{owner}.sync_reference must be one of its tracks ({', '.join(tracks)}) or None, "
            f"got {reference!r}"
        )
    if (
        isinstance(tolerance_ms, bool)
        or not isinstance(tolerance_ms, int | float)
        or not math.isfinite(tolerance_ms)
        or tolerance_ms < 0
    ):
        raise TypeError(
            f"{owner}.sync_tolerance_ms must be a finite number of milliseconds of at least 0, "
            f"got {tolerance_ms!r}"
        )


def _check_late(owner: str, deadline_ms: Any, on_late: Any) -> None:
    """Check a class's ``sync_deadline_ms`` and ``on_late`` settings.

    Raises:
        TypeError: ``sync_deadline_ms`` is neither ``None`` nor a finite
            number of at least 0, or ``on_late`` is not one of
            :data:`~reactor_runtime.apps.robot.sync.ON_LATE`.
    """
    if deadline_ms is not None and (
        isinstance(deadline_ms, bool)
        or not isinstance(deadline_ms, int | float)
        or not math.isfinite(deadline_ms)
        or deadline_ms < 0
    ):
        raise TypeError(
            f"{owner}.sync_deadline_ms must be None or a finite number of milliseconds of at "
            f"least 0, got {deadline_ms!r}"
        )
    if not isinstance(on_late, str) or on_late not in ON_LATE:
        raise TypeError(f"{owner}.on_late must be one of {', '.join(ON_LATE)}, got {on_late!r}")


def _check_results(owner: str, max_episode_steps: Any, save_observations: Any) -> None:
    """Check a class's ``max_episode_steps`` and ``save_observations`` settings.

    Raises:
        TypeError: ``max_episode_steps`` is neither ``None`` nor an ``int`` of
            at least 1, or ``save_observations`` is not a ``bool``.
    """
    if max_episode_steps is not None and (
        isinstance(max_episode_steps, bool)
        or not isinstance(max_episode_steps, int)
        or max_episode_steps < 1
    ):
        raise TypeError(
            f"{owner}.max_episode_steps must be None or an int of at least 1, "
            f"got {max_episode_steps!r}"
        )
    if not isinstance(save_observations, bool):
        raise TypeError(
            f"{owner}.save_observations must be True or False, got {save_observations!r}"
        )


def _tolerance_us(tolerance_ms: float) -> int:
    """Return *tolerance_ms* in whole microseconds."""
    return round(tolerance_ms * 1000)


def _windows(
    history: HistoryWindow,
    capture_time_us: int,
    skew_us: Mapping[str, int],
    parts: Mapping[str, _Received],
) -> dict[str, tuple[Any, ...]] | None:
    """Return the history window of every track the capture holds, or ``None`` to wait."""
    windows: dict[str, tuple[Any, ...]] = {}
    for name, part in parts.items():
        item = part.item if name == STATE_TRACK else part.item.data
        window = history.window(
            name,
            capture_time_us,
            capture_time_us + skew_us[name],
            item,
            fits=None if name == STATE_TRACK else _same_shape,
        )
        if window is None:
            return None
        windows[name] = window
    return windows


def _same_shape(older: Any, newest: Any) -> bool:
    """Return whether two camera frames have the same shape, so they stack."""
    return np.shape(older) == np.shape(newest)


def _stack_states(states: tuple[Any, ...]) -> dict[str, list[Any]]:
    """Return each key of *states* with its value in every one, oldest first.

    A key missing from a state has ``None`` in that state's place.
    """
    keys = dict.fromkeys(key for state in states for key in state)
    return {key: [state.get(key) for state in states] for key in keys}


def _check_horizon(owner: str, horizon: Any) -> None:
    """Check a class's ``horizon``.

    Raises:
        TypeError: ``horizon`` is neither ``None`` nor an ``int`` of at least 1.
    """
    if horizon is None:
        return
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise TypeError(f"{owner}.horizon must be None or an int of at least 1, got {horizon!r}")


def _check_history(owner: str, history: Any, fill: Any, fps_pinned: bool) -> None:
    """Check a class's ``history`` and ``history_fill`` settings.

    Raises:
        TypeError: ``history`` is not an ``int`` of at least 1, ``history_fill``
            is not one of :data:`~reactor_runtime.apps.robot.history.HISTORY_FILL`,
            or ``history`` is above 1 on a class that declares no ``fps``.
    """
    if isinstance(history, bool) or not isinstance(history, int) or history < 1:
        raise TypeError(f"{owner}.history must be an int of at least 1, got {history!r}")
    if not isinstance(fill, str) or fill not in HISTORY_FILL:
        raise TypeError(
            f"{owner}.history_fill must be one of {', '.join(HISTORY_FILL)}, got {fill!r}"
        )
    if history > 1 and not fps_pinned:
        raise TypeError(
            f"{owner}.history is {history}, which spaces its window 1 / fps apart, but the "
            "class declares no fps; declare fps or set history to 1"
        )


def _raise_failed(readers: list[asyncio.Task[None]]) -> None:
    """Raise the error a camera reader ended with, if one did."""
    for reader in readers:
        if reader.done() and not reader.cancelled():
            error = reader.exception()
            if error is not None:
                raise error


def _encode_into(files: dict[str, bytes], name: str, record: Mapping[str, Any], step: int) -> None:
    """Add *record* to *files* as JSON under *name*, or log and leave it out when it cannot be."""
    try:
        files[name] = encode_json(record)
    except (TypeError, ValueError) as unsavable:
        logger.warning("step result file not saved", file=name, step=step, reason=str(unsavable))
